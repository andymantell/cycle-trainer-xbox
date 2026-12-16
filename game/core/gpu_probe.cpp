#include "gpu_probe.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

const std::vector<ProbeConfig>& probeConfigs() {
  static const std::vector<ProbeConfig> kConfigs = [] {
    std::vector<ProbeConfig> c;
    auto add = [&](const char* name, void (*change)(ProbeSwitches&)) {
      ProbeConfig p;
      p.name = name;
      change(p.sw);
      c.push_back(p);
    };
    // (The first three are what text() fits the per-pixel cost from.)
    add("baseline (70% resolution)", [](ProbeSwitches&) {});
    add("50% resolution", [](ProbeSwitches& s) { s.scale = 0.5f; });
    add("100% resolution", [](ProbeSwitches& s) { s.scale = 1.0f; });
    add("shadow maps half size", [](ProbeSwitches& s) { s.shadowMapScale = 0.5f; });
    add("no scenery in the shadow maps", [](ProbeSwitches& s) { s.shadowScenery = false; });
    add("no land in the shadow maps", [](ProbeSwitches& s) { s.shadowLand = false; });
    add("nothing in the shadow maps", [](ProbeSwitches& s) { s.shadows = false; });
    add("no scenery in the scene", [](ProbeSwitches& s) { s.sceneScenery = false, s.grass = false, s.detail = false, s.trees = false; });
    add("no land in the scene", [](ProbeSwitches& s) { s.sceneLand = false; });
    add("no grass", [](ProbeSwitches& s) { s.grass = false; });
    add("no wild flowers", [](ProbeSwitches& s) { s.flowers = false; });
    add("no detail on the ground", [](ProbeSwitches& s) { s.detail = false; });
    add("no instanced trees", [](ProbeSwitches& s) { s.trees = false; });
    add("trees' shadows at full detail (as before)", [](ProbeSwitches& s) { s.treeShadowLevels = 1; });
    add("trees' shadows lighter still (levels at 1/4)", [](ProbeSwitches& s) { s.treeShadowLevels = 0.25f; });
    add("no boulders (the instanced rocks)", [](ProbeSwitches& s) { s.boulders = false; });
    add("boulders without moss, lichen or soil", [](ProbeSwitches& s) { s.rockMoss = false; });
    add("detail levels at 8 and 22 m (as before)", [](ProbeSwitches& s) { s.detailNear = 8, s.detailLite = 22; });
    add("detail levels at 12 and 30 m", [](ProbeSwitches& s) { s.detailNear = 12, s.detailLite = 30; });
    add("no rider wake", [](ProbeSwitches& s) { s.wake = false; });
    add("no tyre tracks", [](ProbeSwitches& s) { s.tracks = false; });
    add("no particles", [](ProbeSwitches& s) { s.particles = false; });
    add("no wildlife", [](ProbeSwitches& s) { s.fauna = false; });
    add("grass reach 32 m (as before)", [](ProbeSwitches& s) { s.grassReach = 32; });
    add("far scenery tile by tile (as before)", [](ProbeSwitches& s) { s.farGroups = false; });
    add("shadow filter 2x2 (pcf_lite)", [](ProbeSwitches& s) { s.pcfLite = true; });
    add("near shadow maps every frame (as before)", [](ProbeSwitches& s) { s.nearShadowEvery = 1; });
    add("no cloud shadows (timing only)", [](ProbeSwitches& s) { s.cloudShadows = false; });
    add("no mean-colour reads (timing only)", [](ProbeSwitches& s) { s.meanReads = false; });
    add("no rider", [](ProbeSwitches& s) { s.rider = false; });
    add("no depth pre-pass (as before)", [](ProbeSwitches& s) { s.prepass = false; });
    add("no temporal antialiasing (TAA)", [](ProbeSwitches& s) { s.taa = false; });
    add("post-processing on the main queue (async compute off)", [](ProbeSwitches& s) { s.async = false; });
    add("no ambient occlusion (AO)", [](ProbeSwitches& s) { s.ao = false; });
    add("no bounced light (GI, as before)", [](ProbeSwitches& s) { s.gi = false; });
    add("bounced light without the canopy map", [](ProbeSwitches& s) { s.canopy = false; });
    add("one shared ground set, no patches (as before)", [](ProbeSwitches& s) { s.scannedGround = false; });
    add("bark: full-size scans without relief", [](ProbeSwitches& s) { s.barkRelief = false; });
    add("bark: the atlases' strips only (as before)", [](ProbeSwitches& s) { s.fullBark = s.barkRelief = false; });
    add("leaf shadows cut out with the 8x filter (as before)", [](ProbeSwitches& s) { s.shadowLinearCutout = false; });
    add("the land's shadows through the leaf shader (as before)", [](ProbeSwitches& s) { s.shadowSolidLand = false; });
    add("leaf-by-leaf shadows within 45 m only", [](ProbeSwitches& s) { s.nearMapDetail = 45; });
    add("leaf-by-leaf shadows within 25 m only", [](ProbeSwitches& s) { s.nearMapDetail = 25; });
    // (Of the preset's distance: 150 m from the chase camera at Medium.)
    add("full-detail scenery twice as far (as before)", [](ProbeSwitches& s) { s.lodScale = 2; });
    add("full-detail scenery 2/3 as far", [](ProbeSwitches& s) { s.lodScale = 2.0f / 3; });
    add("full-detail scenery 1/2 as far", [](ProbeSwitches& s) { s.lodScale = 0.5f; });
    // The weather's (with --weather: morning has mist, rain all four).
    add("weather: no mist", [](ProbeSwitches& s) { s.mist = false; });
    add("weather: no wet ground or puddles", [](ProbeSwitches& s) { s.wet = false; });
    add("weather: no falling rain", [](ProbeSwitches& s) { s.rain = false; });
    add("weather: fair-weather clouds", [](ProbeSwitches& s) { s.cloud = false; });
    add("weather: none of it", [](ProbeSwitches& s) { s.mist = s.wet = s.rain = s.cloud = false; });
    add("no light shafts", [](ProbeSwitches& s) { s.shafts = false; });
    add("reflections as before (water's shorter march, the rain's puddles the sky only)", [](ProbeSwitches& s) { s.reflections = false; });
    add("clouds as before (no volumetric clouds)", [](ProbeSwitches& s) { s.clouds = false; });
    // (Again at the end: how far the same thing drifts over the run.)
    add("baseline again", [](ProbeSwitches&) {});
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
    for (const std::string& word : words) in = in || lower(cfg[size_t(i)].name).find(word) != std::string::npos;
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

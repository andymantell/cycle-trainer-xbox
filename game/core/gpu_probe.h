// The GPU probe (launch args: --probe woods): what each part of a frame
// costs on the hardware, measured rather than guessed. The rider is stood
// still at one place (a scenery tour stop, so the camera sees the same
// thing every frame) and the picture is drawn in a row of configurations,
// each a few seconds: the baseline, then one thing changed at a time (the
// resolution, the shadow map's size, no scenery in the shadow maps, no
// scenery in the scene, ...). The GPU's own timings of each pass go into
// a table, and from it: how much of the scene pass is per pixel and how
// much isn't (vertices, draws), and what each thing costs against the
// baseline.
//
// Here: the configurations, the timing and the report. Plain logic; the
// host applies a configuration's switches (the renderer's quality) and
// StageDemo the ones about what is drawn.
#pragma once
#include <string>
#include <vector>

#include "detail.h"
#include "geo_cull.h"
#include "perf_report.h"

// What a configuration draws with. The defaults are the baseline's.
struct ProbeSwitches {
  float scale = 0.7f;           // the 3D picture's resolution, of the output's (dynamic resolution is off meanwhile)
  float shadowMapScale = 1.0f;  // the shadow maps' size, of the quality preset's
  bool taa = true;              // temporal antialiasing
  bool shadows = true;          // anything at all drawn into the shadow maps
  bool shadowLand = true, shadowScenery = true;  // the land, and what stands on it, in the shadow maps
  bool sceneLand = true, sceneScenery = true;    // and in the scene
  bool grass = true;            // the grass blades (scene only)
  bool grassNew = true;         // the sward and its own shader (grass.h gGrassNew), or the tufts as before
  bool grassGround = true;      // the land under and past the sward shaded as grass (world_ps grassGround)
  bool grassFine = true;        // the finer leaves close by (grass.h gGrassFine)
  bool grassFirst = true;       // drawn before the land's lit pass (grass.h gGrassFirst), or after it
  bool grassCull = true;        // the clumps sorted by the graphics card (grass.h gGrassCull), or a square at a time
  bool flowers = true;          // the wild flowers in it
  bool detail = true;           // the small things on the ground (detail.h), both passes
  bool trees = true;            // the instanced trees (Scenery::treeLayer), every pass
  float detailNear = 0, detailLite = 0;  // > 0: the detail's levels change at these distances (detail.h)
  float treeShadowLevels = 0;   // > 0: the trees' shadow levels at this share of their distances (detail.h)
  bool boles = true;            // the trees' boles of modelled bark (detail.h gBoles)
  bool plantShader = true;      // the instanced plants by a shader of their own (detail.h gPlantShader)
  bool boulders = true;         // the instanced boulders (detail.h gDetailBoulders), both passes
  bool rockMoss = true;         // their moss, lichen and soil in the shader (detail.h gRockMoss)
  float grassReach = 0;         // > 0: the blades reach this far (metres) instead of kGrassReach
  bool farGroups = true;        // far scenery merged by blocks (FarGroups), or tile by tile as before
  bool pcfLite = false;         // the lit pass's shadow filter 2 x 2 (Renderer::shadowPcfLite)
  int nearShadowEvery = 2;      // the near maps' still world every Nth frame, the rider every frame (Renderer::shadowNearEvery)
  // Timing only (the picture is wrong): no cloud shadows, no mean-colour reads.
  bool cloudShadows = true, meanReads = true;
  bool groundReadsEvery = false;  // the ground's photos read also where they add nothing (grass.h gGroundReadsEvery)
  bool rider = true;            // the rider and bike, and their shadow
  bool wake = true;             // the plants pushed aside by the bike (wake.h)
  bool tracks = true;           // the tyre tracks behind it
  bool ruts = true;             // the snow it presses down (rut.h)
  bool particles = true;        // dust, spray, mud and leaves (particles.h)
  bool fauna = true;            // the wildlife (fauna.h)
  // The shadow maps' ways that can be turned back to how they were
  // (Renderer::shadowLinearCutout, shadowSolidLand).
  bool shadowLinearCutout = true, shadowSolidLand = true;
  bool upscale = true;  // temporal upscaling (Renderer::setTemporalUpscale; off: antialiased small and stretched, as before)
  bool prepass = true;  // the scene's depth pre-pass (Renderer::depthPrepass)
  // The passes after the scene on the async compute queue (Renderer::
  // asyncCompute; off: after the scene on the main queue). Compare frame
  // times, not GPU totals: with it on, the total leaves out the compute queue.
  bool async = true;
  bool ao = true;  // the ambient occlusion (Renderer::ambientOcclusion)
  bool gi = true;  // bounced light (Renderer::globalIllumination)
  bool canopy = true;  // its canopy half (Renderer::canopyLight)
  // Each biome's own scanned ground with its patches (Renderer::
  // scannedGround), or the one shared set, as before.
  bool scannedGround = true;
  // The trees' bark from the full-size scans (Renderer::fullBark), and its
  // relief (barkRelief), or the atlases' strips, as before.
  bool fullBark = true, barkRelief = true;
  // Full-detail shadows this close to the camera in the near shadow maps,
  // the far layer's (impostors, stand-ins) beyond (ViewTuning::
  // nearMapDetail); 0: as it is.
  float nearMapDetail = 0;
  // Full-detail scenery this much of the usual distance from the camera
  // (ViewTuning::lodDistance, 150 m from the chase camera at Medium), the far
  // layer (impostors, stand-ins) beyond.
  float lodScale = 1;
  // The weather's parts (core/weather.h; Renderer::probeNoMist, probeNoWet,
  // probeNoRain, probeFairClouds), each off to time it: run the probe with
  // --weather <key> for a weather that has them.
  bool mist = true, wet = true, rain = true, cloud = true;
  bool front = true;  // showers as a front with an edge, a rainbow (Renderer::probeNoFront; off: rain cloud all over)
  bool shafts = true;  // the light shafts (Renderer::lightShafts)
  bool reflections = true;  // reflections in water and puddles (Renderer::reflections)
  bool fog = true;  // the volumetric fog (Renderer::volumetricFog; off: the mist per pixel and the shafts, as before)
  bool riderMud = true;  // mud and dust on the rider and bike (rider_dirt.h; StageDemo::shot)
  bool riderLook = true;  // the rider and bike's cloth sheen, gloss and metal (Renderer::riderLook; off: all one plastic, as before)
  int gpuMarks = -1;      // Renderer::gpuMarks (-1: as the game was started)
  bool clouds = true;  // the volumetric clouds (Renderer::volumetricClouds; off: the old ones)
  bool streams = true;    // the streams worked out (stream_sim.h); false: the land's own drawn there
  bool skyField = true;   // the shade by the sky each place sees (sky_map.h gSkyField)
  bool realWater = true;  // waves, soft mirrors and surf (lighting.h gRealWater)
  bool oneWind = true;  // one wind for everything (wind.h)
  bool farCover = true;  // the far land's cover (lighting.h gFarCover)
  bool lodFade = true;     // levels of detail cross-fading (lighting.h gLodFade)
  int lodFadeParts = 31;   // which parts of it (lighting.h gLodFadeParts)
  float patchError = 0;     // how far off the scan a boulder's patches may be, pixels (patches.h gPatchError); 0: as asked for
  float meshError = 0;      // the same for the land, tiles, bike and rider (gMeshError)
  int geoCull = kCullOn;          // what the GPU leaves undrawn (geo_cull.h gGeoCull), of what is asked for
  bool shadowSteady = true;  // shadows that hold still (lighting.h gShadowSteady)
  bool softShadows = true;  // shadows that soften with distance (lighting.h gSoftShadows)
  bool cloudBeams = true;  // sunbeams through gaps in the clouds (lighting.h gCloudBeams)
  bool roughLight = true;  // rough surfaces lit as rough, moss with a nap (lighting.h gRoughLight)
  bool bedLight = true;  // the sun drawn into moving lines on beds under water (lighting.h gBedLight)
  bool snowSparkle = true;  // (lighting.h gSnowSparkle)
  bool mossShells = true;  // moss standing off the stones close by (lighting.h gMossShells)
  bool shadowFade = true;  // shadows further and fading (lighting.h gShadowFade)
  bool skyLight = true;   // the shade lit by the drawn sky (lighting.h gSkyLight)
  bool wetMirrors = true;  // wet ground mirrors what is round it (lighting.h gWetMirrors)
  bool leafLight = true;  // sunlight through the leaves (lighting.h gLeafLight)
  bool leafSprays = true;  // the nearest trees' leaves in clumps (leaf_sprays.h gLeafSprays)
  bool leafFlutter = true; // the clumps turn on their twigs in the wind (gLeafFlutter)
  float leafReach = 0;     // how far the leaves in clumps go, metres (gTreeSpray; 0: as it is)
  bool leafEdges = true;   // leaf cards seen edge on fade out (gLeafEdgeFade)
  bool forestFloor = true;  // the woodland floor (lighting.h gForestFloor)
  bool contact = false;  // contact shadows (lighting.h gContactShadows; off by default)
};

struct ProbeConfig {
  std::string name;  // "shadow map half size"
  ProbeSwitches sw;
  // In the default run (no --probe-only): what a frame is made of, broadly.
  // The rest (mostly "as before" switches whose question is settled, and
  // the weather's) only when asked for by name, or with --probe-only all.
  bool core = false;
  // The areas it's about, space-separated: res shadows scenery trees land
  // grass detail rocks rider fauna post bark lod weather clouds water.
  // --probe-only takes these as well as words of the name.
  std::string tags;
};
const std::vector<ProbeConfig>& probeConfigs();
// Which of probeConfigs() a run draws, in order. only: comma-separated
// words ("scenery,shadow_maps", "_" for a space), any configuration whose name has one in
// it (case ignored) or that has it as a tag (ProbeConfig::tags: "trees,clouds"), between the baseline and "baseline again", which are
// always drawn; empty: the core ones (ProbeConfig::core); "all": every one.
// (--probe-only: a quicker run that times just what a change is about;
// "baseline" alone: the two baselines, a few seconds a place.)
std::vector<int> probeSelection(const std::string& only);

class GpuProbe {
 public:
  // Each configuration: frames for this long thrown away (the targets are
  // made again, the GPU's timings arrive a few frames late), then timed.
  // (Was 1.5 s and 3 s: on the Xbox the same configuration repeats to
  // within 0.01 ms, so a second of frames says as much as three. Checked
  // on the Xbox, PR 219: 1 s and 3 s agree within 0.15 ms on 15 of 17;
  // the two that didn't followed a big change, so the settle is 1.25 s.
  // A run can ask for longer: --probe-time.)
  static constexpr float kSettle = 1.25f, kMeasure = 1.0f;
  static constexpr float kFirstSettle = 3.0f;  // the stage has only just gone up

  // place: where it is, for the report ("Autumn woods: Through the woods");
  // only: probeSelection's; measure: seconds timed (0: kMeasure).
  void start(const std::string& place, const std::string& only = "", float measure = 0);
  bool on() const { return on_; }      // running: the host holds the ride still and applies switches()
  bool done() const { return done_; }  // every configuration timed
  int config() const { return at_; }   // which one of this run's is being drawn now
  int configs() const { return int(sel_.size()); }  // how many this run draws
  const std::string& place() const { return place_; }
  const ProbeSwitches& switches() const;
  // The last frame's timings (as the performance report's), and how long it took.
  void frame(const PerfSample& s);
  // "GPU probe: 3 of 13, shadow map half size"
  std::string progress() const;
  // The report: the table, and what it says.
  std::string text(const PerfSetup& setup) const;

  struct Result {
    int frames = 0, gpuFrames = 0;
    double frameMs = 0;
    double gpu[kPerfPasses] = {};
    double shadowDraws = 0, sceneDraws = 0, shadowTris = 0, sceneTris = 0;
    // Averages (0 with no frames).
    double pass(int p) const { return gpuFrames ? gpu[p] / gpuFrames : 0; }
  };
  const std::vector<Result>& results() const { return results_; }  // one for each of this run's configurations

 private:
  bool on_ = false, done_ = false;
  int at_ = 0;
  float clock_ = 0;  // seconds in this configuration
  float measure_ = kMeasure;
  std::string place_;
  std::vector<int> sel_;  // probeConfigs() indices, in the order drawn
  std::vector<Result> results_;
  const ProbeConfig& cfg(int i) const { return probeConfigs()[size_t(sel_[size_t(i)])]; }
};

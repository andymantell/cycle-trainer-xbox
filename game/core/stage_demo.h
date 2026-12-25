// A stage to look at before there's a game round it (G2): the hosts build
// one the way cycle-trainer's --shot does (the climb, seed 7, unless told
// otherwise) and ride along it on the fake trainer, so the renderer can be
// seen and checked on the desktop, in CI and on the Xbox.
#pragma once
#include <atomic>
#include <cstdio>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "geo_cull.h"
#include "gpu_probe.h"
#include "graphics.h"
#include "ride.h"
#include "rider.h"
#include "stage.h"
#include "stage_view.h"
#include "tour.h"
#include "companion.h"
#include "fauna.h"
#include "particles.h"
#include "rider_dirt.h"
#include "stream_sim.h"
#include "wake.h"
#include "rut.h"

struct DemoOptions {
  std::string mode = "climb";  // as cycle-trainer's --mode
  unsigned seed = 7;
  std::string biome;  // a biome key (biome.h); empty: the course's own
  // A weather key (weather.h: fair, morning, evening, overcast, rain, wet)
  // for every stage, the tour's and the probe's too; empty: fair, except
  // "natural": each stage's own, as a ride picks it.
  std::string weather;
  bool mtb = false;
  Quality quality = Quality::Medium;
  ShotView view = ShotView::Chase;
  float s = 600;  // where the rider is along the stage, metres
  float zoom = 1;
  float orbit = 0;  // degrees round the rider (--orbit; the riding cameras only)
  float watts = 240;  // what the fake trainer rides at
  // A close look at a water feature instead of the rider's camera, for
  // checking them in shots: fall, brook, gully or river, with an index
  // after a colon (fall:1). Empty: the view's own camera.
  std::string look;
  std::string route;  // a named route's id (--route lustleigh_cleave): ridden as the classic card rides it
  // The grass (grass.h) drawn or not: off only to time what it costs (--grass off).
  bool grass = true;
  // The grass as it was (--grass old): tufts lit as the land, the ground under them as it is.
  bool grassOld = false;
  // The small things on the ground (detail.h): off only to time them (--detail off);
  // --detail-reach N scales every reach (1 as placed).
  bool detail = true;
  // The new real-height trees, drawn instanced (Scenery::treeLayer), or the old ones (--trees new|old).
  bool trees = true;
  float detailReach = 0;
  float detailNear = 0, detailLite = 0;  // --detail-lod near,lite: where the levels change (detail.h)
  bool boles = true;  // --boles on|off: the trees' boles of modelled bark drawn (detail.h gBoles)
  int shortShaders = kShortAll;  // --short-shaders on|off|N: which meshes have shaders of their own (detail.h gShortShaders)
  bool boulders = true;  // --boulders on|off: the instanced boulders drawn (detail.h gDetailBoulders)
  bool moss = true;      // --moss on|off: their moss, lichen and soil (detail.h gRockMoss)
  bool flowers = true;
  bool grassFine = true;  // the finer leaves close by (grass.h gGrassFine): --grass-fine off, without them
  bool grassFirst = true;  // the grass before the land's lit pass (grass.h gGrassFirst): --grass-first off, after it
  bool groundReadsEvery = false;  // --ground-reads every: the ground's photos all read, as before (grass.h gGroundReadsEvery)
  bool grassCull = true;  // the grass's clumps sorted by the graphics card (grass.h gGrassCull): --grass-cull off, a square at a time
  // The rider's mark on the world (wake.h): the plants pushed aside and
  // the tyre tracks (--wake off: neither, to time them).
  bool wake = true;
  bool mud = true;  // the trails' mud and puddles (mud.h): --mud off, to time them
  // Mud and dust building up on the rider and the bike (rider_dirt.h):
  // --rider-mud on (as the ride leaves him: the default), off (clean), or
  // an amount 0..1 to see him so (the colour the ground's where he is).
  // Set for each picture, like the camera (place()).
  bool riderMud = true;
  float riderMudAmount = -1;  // < 0: as ridden
  // --lineup on: every tree model side by side along the road instead of the
  // scenery (scenery.h gLineup), for judging them; temporary.
  bool lineup = false;
  bool trailNew = true;  // the trail's wear drawn per pixel over the land's own look (trail_wear.h): --trail old, as before
  bool naturalPlace = true;  // trail-edge plants in stretches and ferns in patches (scenery.cpp): --placement old, as before
  bool deadwood = true;  // fallen trunks and old stumps as scanned, in patches (scenery.h gDeadwood): --deadwood old, the modelled ones
  bool grassTone = true;  // each green biome's grass toned from photos, not lime (grass.h gGrassTone): --grass-tone old, as before
  bool ruts = true;  // snow the wheels press down for real (rut.h): --ruts off, flat prints as before
  bool trailLook = true;  // each biome's trail: width that swells and narrows, second lines, stones, leaves (trail_wear.h): --trail-look off, as before
  bool walls = true;  // the dry-stone walls (walls.h): --walls off, to time them
  bool erosion = true;  // the land worn into gullies and spurs (erosion.h): --erosion off, as before
  bool contact = false;  // contact shadows (lighting.h gContactShadows): --contact on (off by default: barely visible for their cost)
  bool farCover = true;  // the far land's cover (lighting.h gFarCover): --farcover off, as before
  bool lodFade = true;     // levels of detail cross-fade (lighting.h gLodFade): --lod-fade off, as before
  float patchError = 2;  // how far off its scan a boulder in patches may be, pixels (patches.h gPatchError): --patch-error N
  float meshError = 1;   // the same for the land, the scenery's tiles, the bike and the rider (gMeshError): --mesh-error N
  int geoCull = kCullOn;  // what the GPU leaves undrawn (geo_cull.h gGeoCull): --gpu-cull on|off|<sum of its parts>
  bool shadowSteady = true;  // shadows that hold still (lighting.h gShadowSteady): --shadow-steady off
  float softShadows = 1;  // shadows that soften with distance, the sun's size (lighting.h gSoftShadows): --soft-shadows off|N
  float cloudBeams = 1;  // sunbeams through gaps in the clouds, and their strength (lighting.h gCloudBeams): --cloud-beams off|N
  float roughLight = 1;  // rough surfaces lit as rough, moss with a nap (lighting.h gRoughLight): --rough-light off|N
  float bedLight = 1;  // moving light on beds under water (lighting.h gBedLight): --bed-light off|N
  float snowSparkle = 1;  // (lighting.h gSnowSparkle): --snow-sparkle off|N
  float mossShells = 1;  // moss standing off the stones close by, how tall (lighting.h gMossShells): --moss-shells off|N
  bool shadowFade = true;  // shadows further, fading out at their edge (lighting.h gShadowFade): --shadow-fade off
  bool skyLight = true;   // the shade lit by the drawn sky (lighting.h gSkyLight): --sky-light off, as before
  bool wetMirrors = true;  // wet ground mirrors what is round it (lighting.h gWetMirrors): --wet-mirror off, as before
  bool lightMoves = true;  // the weather moving on along the stage (lighting.h gLightMoves): --light-moves off, as before
  int fronts = 1;  // showers that arrive, and rainbows (lighting.h gWeatherFronts): --fronts off|on|ahead|behind
  bool leafLight = true;  // sunlight through the leaves (lighting.h gLeafLight): --leaf-light off, as before
  bool leafSprays = true;  // the nearest trees' leaves in clumps, not flat cards (leaf_sprays.h gLeafSprays): --leaves cards, as before
  bool leafFlutter = true; // the clumps turn on their twigs in the wind (gLeafFlutter): --leaf-flutter off
  float leafReach = 0;     // how far the leaves in clumps go, metres (gTreeSpray; 0: kTreeSpray): --leaf-reach N
  bool leafEdges = true;   // leaf cards seen edge on fade out (gLeafEdgeFade): --leaf-edges off (--leaves cards too)
  bool skyField = true;   // the shade lit by as much of the sky as each place sees (sky_map.h): --sky-field off, as before
  bool realWater = true;  // the sea and lakes as real water (lighting.h gRealWater): --water old, as before
  bool rivers = true;   // the wide rivers' new banks, beds and water (landform.h gRivers): --rivers old, as before (builds the stage again)
  bool oneWind = true;    // one wind moves the trees, grass, water, leaves, rain and sound (wind.h): --wind old, as before
  bool streams = true;  // streams worked out, and the stones they break on (stream_sim.h gStreams): --streams old, as before (builds the stage again)
  bool waterChop = true;  // lakes and the sea ruffled by wind waves (lighting.h gWaterChop): --water-chop off, as before
  bool farCrags = true;  // crags and scree on the far steep ground (lighting.h gFarCrags): --crags off, as before
  bool forestFloor = true;  // the woodland floor under the canopy (lighting.h gForestFloor): --floor off, as before
  bool toneFilm = true;  // the filmic tone curve (lighting.h gToneFilm): --tone old, as before
  bool particles = true;  // dust, spray, mud, leaves (particles.h): --particles off, to time them
  CompanionKind companion = CompanionKind::None;  // --friend dog|cat: who runs ahead (companion.h)
  bool fauna = true;      // the wildlife (fauna.h): --fauna off, to time it
  // Bird mode (--bird-mode on; Andy's cat's): no HUD, the camera following
  // one kind of bird after another round the places, stage after stage.
  bool birdMode = false;
  // --still on: the rider held where --s puts them, to time a frame there
  // (left to itself the bike rolls on, down a hill and over the finish).
  bool still = false;
  float grassReach = 0;  // > 0: how far the grass reaches (--grass-reach N; kGrassReach otherwise)  // the wild flowers in it (--flowers off)
  // Full-detail shadows this close in the far shadow map (ViewTuning::
  // farMapDetail), to time against the default; below 0, the default.
  float farMapDetail = -1;
  float lodScale = 1;  // full-detail scenery this much of the usual distance from the camera: --lod-scale
  float nearMapDetail = -1;  // the same for the near maps (ViewTuning::nearMapDetail): --near-map-detail
  // The GPU probe (gpu_probe.h): the rider held still at a scenery tour
  // stop whose name has this in it ("woods": Through the woods), on the
  // tour's leg for --biome (Autumn woods unless given), while the frame is
  // timed one configuration after another. Empty: no probe.
  // Several places, one after another into one report: separated by ";",
  // each with its own biome after an "@" ("woods@autumn;summit@alpine").
  // "heavy": kProbeHeavy, the tour's slowest places.
  std::string probe;
  // Only the probe's configurations with one of these comma-separated
  // words in their names, between the baselines (probeSelection): --probe-only.
  std::string probeOnly;
  // Seconds each configuration is timed (0: GpuProbe::kMeasure): --probe-time.
  float probeTime = 0;
  // Which of the journey's stages to start on (0: the first; a climb's col
  // is on its second, 1). --s summit puts the rider 60 m before the top.
  int stage = 0;
  bool atSummit = false;
};

// The tour's slowest places on the Xbox (perf report 0.1.413, Scenery tour),
// as --probe heavy.
extern const char* const kProbeHeavy;

// Reads one option (and its value) the hosts share: --mode --seed --biome
// --bike road|mtb --weather --quality --view --s --zoom --look --grass new|old|off --flowers on|off --detail on|off --detail-reach N --far-map-detail --probe
// --probe-only --stage. false if it isn't one.
bool parseDemoOption(const std::string& key, const std::string& value, DemoOptions& o);
extern const char* const kDemoOptionNames[];  // the keys above, null ended

// What the Xbox app starts with when LocalState holds launch-args.txt (put
// there through the Device Portal: tools/xbox.py shoot), since the portal
// can't pass launch arguments. The desktop's flags, space or line
// separated: the demo options above, and
//   --screen menu|ride   the ride screen (as usual), or straight into a ride (default)
//   --screen places|routes|riders   the ride screen's other pages: where to ride, the classic routes, who's riding
//   --perf               the GPU's timings on screen (as the pad's View button)
//   --prepass on|off     the depth pre-pass (default on)
//   --async on|off       the passes after the scene on the async compute queue (default on)
//   --ground new|old     each biome's own scanned ground (default), or the one shared set
//   --bark new|flat|old  the trees' bark from the full-size scans with relief (default), without, or the atlases' strips
//   --gi on|off          bounced light (default on)
//   --reflect on|off     reflections in water and puddles (default on; off: as before)
//   --clouds new|old     the big volumetric clouds (default), or the old, smaller ones
//   --upscale new|old    a smaller 3D picture built up over frames (default), or just stretched
//   --res 70             the 3D picture held at 70% of the screen's size (no dynamic resolution)
// shot-list.txt in LocalState instead is a list of pictures for one run
// (shot_list.h: tools/xbox.py shots).
struct LaunchArgs {
  DemoOptions demo;
  std::string screen = "ride";
  bool perf = false;
  bool prepass = true;  // --prepass on|off: the renderer's depth pre-pass (Renderer::depthPrepass), to time it
  bool async = true;  // --async on|off: Renderer::asyncCompute, to time it
  bool ground = true;  // --ground new|old: Renderer::scannedGround
  bool bark = true, barkRelief = true;  // --bark new|flat|old: Renderer::fullBark, barkRelief
  bool gi = true;  // --gi on|off: Renderer::globalIllumination (bounced light)
  bool reflect = true;  // --reflect on|off: Renderer::reflections
  bool clouds = true;  // --clouds new|old: Renderer::volumetricClouds
  bool fog = true;  // --fog new|old: Renderer::volumetricFog
  bool riderLook = true;  // --rider-look new|old: Renderer::riderLook (cloth sheen, gloss and metal on the rider and bike)
  int gpuMarks = 1;       // --gpu-marks off|passes|draws (0..2): Renderer::gpuMarks, how closely a GPU loss is placed in the log
  // --fps 30|60: the frame rate the game locks to (one frame per 2 vblanks
  // or per 1; realism step 4: 30 with motion blur, Andy 2026-12-16).
  int fps = 30;
  bool motionBlur = true;  // --motion-blur on|off: Renderer::motionBlur
  bool upscale = true;     // --upscale new|old: Renderer::setTemporalUpscale
  float res = 0;           // --res 70: the 3D picture held at this % of the output's size (0: as the host has it)
  // --weld on|off: off keeps every vertex of every mesh as it was sent
  // (Renderer::weldMeshes), to time against.
  bool weld = true;
  // --mesh-heap gpu|upload: upload leaves the meshes in the memory the CPU
  // wrote them to (Renderer::moveMeshesIn), to time against.
  bool meshesMove = true;
  // --pick S: the ride picked for the tester S seconds after the ride screen
  // is up (the Xbox app; its laptop can't press a button). Under 0: not.
  float pick = -1;
  // A shot list's own (shot_list.h; the desktop's --shot takes the first two too):
  int clip = 0;              // --clip N: after the settle, N frames riding on, each saved (shot_list.h)
  int frames = 0;            // --frames N: frames drawn from the camera's cut to the picture (0: the list's default)
  bool hud = true;           // --no-hud or --hud off: the land alone (a shot list's lines: off unless --hud on)
  std::string format;        // --format jpg|png (empty: the list's default)
  std::vector<std::string> unknown;  // flags it didn't know, for the log
};
// --res's value: "70" (per cent) as 0.7, kept to 25..100; 0 for none.
// (Over 100: more than the screen shows, gathered down into it by the temporal
// upscaling, whose shader reads no more than this: upscale_cs UPTILE.)
constexpr float kMostRes = 1.3f;
float resArg(const std::string& percent);
LaunchArgs parseLaunchArgs(const std::string& text);

class StageDemo {
 public:
  // CPU, then all of it to the GPU (through the mesh backend in place).
  bool build(const DemoOptions& o, std::string* err);
  // A ride of this spec (the ride screen's): its first stage.
  bool build(const WorkoutSpec& spec, bool classic, Quality q, ShotView v, std::string* err);
  // The same on a thread of its own, on every core, while the host draws
  // something else: there's no stage (hasStage()) till finishBehind. Any
  // other build calls it off. Not for launch args' demos.
  void beginBehind(const WorkoutSpec& spec, bool classic, Quality q, ShotView v);
  bool behind() const { return behind_.joinable(); }  // one is under way, or done and not yet taken
  bool behindReady() const;
  bool finishBehind(std::string* err);  // waits if it isn't ready
  StageDemo() = default;
  ~StageDemo();
  // Ride on by dt seconds: onto the journey's next stage at the end of
  // one (or, with loop set, round this one again).
  void advance(float dt);
  bool birdMode() const { return o_.birdMode; }
  // Bird mode has watched this place's birds: the options for the next.
  bool wantsNextBirdStage() const { return o_.birdMode && birdNext_; }
  DemoOptions nextBirdOptions();
  bool loop = false;  // set before the first advance: a ride builds the next stage ahead
  bool paused = false;  // the ride stands still (the world's clock runs on)
  // The rider held where they are, as paused but with nothing said on
  // screen (a shot list's pictures: shot_list.h).
  bool hold = false;
  // The rider and camera where o says (--s, --view, --zoom, --look), on
  // the stage already built.
  void place(const DemoOptions& o);
  // "streams 8572 vertices, 2.1 ms on their own thread": for the probe's log.
  std::string streamsLine() {
    std::string all;
    for (StreamWater* w : {&streams_, &rivers_}) {
      char b[160];
      std::snprintf(b, sizeof b, "%s %d vertices, %.1f ms on their own thread, new water in %.0f%% of the frames up to now", w == &rivers_ ? "; rivers" : "streams",
                    int(w->surface().verts.size()), double(w->runMs()), double(100 * w->freshShare()));
      all += b;
    }
    return all;
  }
  // A shot list's clip: the ride as it is now kept, so the next line's
  // place() starts the same ride again (speed, effort, clock), frame for
  // frame (an on/off pair drifted a few metres apart by frame 100). A
  // camera on the move (--look glide) sets off from here too.
  void keepRide() { kept_ = ride_, keptClock_ = lookFrom_ = clock_, haveKept_ = true; }
  // The frame at the rider's place: picture size w x h.
  StageShot shot(int w, int h);
  void draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj);

  const GraphicsPreset& preset() const { return gfx_; }
  Stage& stage() { return *stage_; }
  const Stage& stage() const { return *stage_; }
  // Where the trail divides at the stage's end (Curation::forks): whether
  // there's a choice open just now, and taking it. The way on is built once
  // it's picked, or at the last moment the first of them.
  bool forkOpen() const;
  void pickFork(int i);
  // The route's stages ridden so far, this one included (Route::stages' indexes; none: no route).
  std::vector<int> legs() const;
  float s() const { return ride_.s; }
  float clock() const { return clock_; }
  const Ride& ride() const { return ride_; }
  const RiderDirt& dirt() const { return dirt_; }
  const Fauna& fauna() const { return fauna_; }
  Fauna& fauna() { return fauna_; }
  // The camera as last shot: where it is and its right (for panning sounds).
  Vector3 eye() const { return lastEye_; }
  Vector3 eyeRight() const { return lastRight_; }
  FakeTrainer& trainer() { return trainer_; }
  // Where the power comes from: null for the fake trainer (trainer()).
  Trainer* source = nullptr;
  RideParams& params() { return params_; }
  // Feel the trail (feel.h): how much of the ground's drag the ride has, a
  // FeelLevel. A build turns it off: set it after. crr() in params() is then
  // the drag under the wheels now.
  int feel = 0;
  // The course after this stage's, once it's built: null until then.
  const Course* courseAhead() const { return ahead_ ? &ahead_->course : nullptr; }
  // Who runs ahead (companion.h): set before a build; and, each frame, how
  // far up the trail the rider's best is.
  CompanionKind friendKind = CompanionKind::None;
  float bestAhead = Companion::kNoPace;
  const Companion& companion() const { return companion_; }
  int jersey = 0;  // the rider's kit (kJerseys), from the next build
  int stageIndex() const { return stage_ ? stage_->index : 0; }
  bool hasStage() const { return bool(stage_); }
  // Ride a stretch before the first frame, so the numbers have settled.
  void warmUp(float seconds);
  ShotView view = ShotView::Chase;
  // Inspecting: move the rider ds metres along the road (within the
  // stage), and the camera turned this many degrees round them.
  void scrub(float ds);
  float orbit = 0;

  // The scenery tour (tour.h): a leg a stage, stop by stop, on the fake
  // trainer. advance() moves it on; the host's frame times go to
  // tourFrame. Once done(), the stage stays as it was.
  struct Tour {
    bool on = false, done = false;
    int stop = 0;
    float atStop = 0;  // seconds at this stop
    std::vector<TourStop> stops;
    std::vector<int> shown;  // obstacle kinds shown so far
    std::vector<TourTiming> timings;
    std::vector<float> frameMs, gpuMs;  // this stop's
    int changed = 0;  // bumped at each new stop, for the caption
  };
  bool buildTour(Quality q, ShotView v, std::string* err);
  WorkoutSpec withWeather(WorkoutSpec s) const;  // DemoOptions::weather applied
  // The GPU probe (DemoOptions::probe): running while probe.on(), when the
  // rider stays put, shot() and draw() follow its switches, and the host
  // gives it each frame's timings and sets the renderer's quality from it.
  GpuProbe probe;
  bool buildProbe(const DemoOptions& o, std::string* err);
  // The probe's next place, built and started; false when there is none.
  bool nextProbeSpot(std::string* err);
  const Tour& tour() const { return tour_; }
  // The last advance()'s parts, for the performance report (ms).
  struct UpdateParts {
    float stream = 0, ahead = 0, particles = 0, wake = 0;
    long streamVerts = 0;
    bool building = false;  // the next stage on the worker threads
  };
  const UpdateParts& updateParts() const { return parts_; }
  void tourStep(int dir);  // to the next (+1) or last (-1) stop
  void tourFrame(float frameMs, float gpuMs);
  void tourEnd();          // stops timing (the last stop's sums kept)
  std::string tourLegName() const;  // "Red rock canyon on the mountain bike"

 private:
  bool lineupNext_ = false;  // --lineup on: the next build is the tree line-up
  DemoOptions o_;
  GraphicsPreset gfx_;
  std::unique_ptr<Journey> journey_;
  int skipStages_ = 0;  // (--stage: courses to pass over before the first stage)
  std::future<std::unique_ptr<Stage>> building_;  // the next stage, on a worker thread
  std::unique_ptr<Stage> ahead_;                   // and once built, going up to the GPU
  bool nextStage(std::string* err);
  void prepare(const WorkoutSpec& spec, bool classic, Quality q, ShotView v);
  bool arrive(std::string* err);
  std::thread behind_;  // beginBehind's, its stage to come in building_
  std::atomic<bool> behindOff_{false};
  WorkoutSpec spec_;  // the ride being built
  static constexpr float kForkFirst = 520, kForkLast = 260;  // metres before the end a choice opens and closes
  int forks() const;
  int forkPicked_ = -1;  // the stage whose choice has been made
  void buildAhead();
  void dropAhead();
  std::unique_ptr<Stage> stage_;
  Rider rider_;
  FakeTrainer trainer_;
  RideParams params_;
  Ride ride_;
  Ride kept_;
  float keptClock_ = 0;
  float lookFrom_ = 0;  // the clock when the shot was placed (--look glide)
  bool haveKept_ = false;
  float clock_ = 0;
  Tour tour_;
  UpdateParts parts_;
  std::vector<std::string> probeSpots_;  // DemoOptions::probe's places
  size_t probeSpot_ = 0;                 // the one being probed
  bool buildProbeSpot(std::string* err);
  bool tourNext_ = false;  // the next build() is the tour's
  void tourArrive();     // the stage just became this leg's
  void tourGo();         // to the stop tour_.stop
  void tourSum();        // the stop's timings into the report
  void lookAtWater(StageShot& sh) const;  // --look
  const Scenery::House* lookHouse() const;  // --look house[:N]
  const Scenery::Oddity* lookOddity() const;  // --look lowtrunk|squeeze|steppingstones[:N]
  const Scenery::House* lookThing() const;  // --look <a model's name>[:N]
  const Obstacle* lookObstacle() const;   // --look roots|logs[:N]
  RiderWake wake_;
  TyreTracks tracks_;
  RutTrail ruts_;
  Particles particles_;
  StreamWater streams_;  // (after stage_: stopped before the stage goes)
  StreamWater rivers_{true};
  void flowStreams(float dt);
  Fauna fauna_;
  Companion companion_;
  void settleFriend();
  const Perch* lookPerch() const;  // --look perch|perchnear|climb|climbside[:N]
  bool filmsClimb() const { return o_.look.rfind("climb", 0) == 0; }
  int summonsLogged_ = 0;
  // Bird mode: how much longer at this place, the place in the round of
  // places, and the still camera.
  float birdFor_ = 0;
  bool birdNext_ = false;
  int birdPlace_ = 0, birdRound_ = 0;
  Vector3 birdEye_{}, birdAt_{};
  void birdStep(float dt);
  mutable bool lookMissLogged_ = false;
  Vector3 lastEye_{}, lastRight_{1, 0, 0};             // the camera's last place, for the particles round it
  Particles::Rolling rolling() const;
  void feelGround(float metres);
  void followWake();            // after the rider moves
  void primeWake();             // as if they had just ridden up to here (shots, the probe)
  void clearWake();             // a new stage
  // The mud on him (rider_dirt.h): what the ground at course distance s
  // gives it, and as if he had ridden the stage to here (shots).
  RiderDirt dirt_;
  float lastWet_ = 0, lastRain_ = 0;  // the weather on the ground at the last shot (Light)
  bool dirtStale_ = false;            // primeDirt at the next shot
  RiderDirt::Ground dirtGround(float s) const;
  void primeDirt();
};

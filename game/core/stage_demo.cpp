#include "stage_demo.h"
#include "geo_cull.h"
#include "threads.h"
#include "walls.h"
#include "feel.h"
#include "erosion.h"
#include "trail_character.h"
#include "trail_wear.h"
#include "load_log.h"

#include <optional>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "biome.h"
#include "weather.h"
#include "detail.h"
#include "lighting.h"
#include "grass.h"
#include "leaf_sprays.h"
#include "meshes.h"
#include "obstacle.h"
#include "patches.h"
#include "profile.h"
#include "stage_draw.h"
#include "today.h"
#include "training.h"

const char* const kDemoOptionNames[] = {"--leaves", "--leaf-edges", "--leaf-flutter", "--leaf-reach", "--gpu-cull", "--patch-error", "--mesh-error", "--deadwood",
                                        "--mode", "--seed", "--biome", "--weather", "--bike", "--rivers", "--quality", "--friend",
                                        "--soft-shadows", "--cloud-beams", "--rough-light", "--bed-light", "--snow-sparkle", "--moss-shells", "--view", "--s",    "--zoom",  "--orbit", "--look", "--water", "--sky-field", "--streams", "--grass", "--flowers", "--grass-reach", "--grass-cull", "--grass-fine", "--grass-first", "--ground-reads", "--far-map-detail", "--near-map-detail", "--lod-scale", "--probe", "--probe-only", "--probe-time", "--stage", "--wake", "--particles", "--fauna", "--route", "--mud", "--detail", "--detail-reach", "--detail-lod", "--bird-mode", "--boulders", "--boles", "--short-shaders", "--moss", "--walls", "--trail", "--trail-look", "--ruts", "--placement", "--contact", "--tone", "--farcover", "--lod-fade", "--shadow-fade", "--shadow-steady", "--floor", "--erosion", "--lineup", "--trees", "--grass-tone", "--water-chop", "--wind", "--crags", "--still", "--rider-mud", nullptr};

// Bird mode: a while at each place, its small birds coming and going in
// front of a still camera on the ground, then on to the next.
static const BiomeId kBirdPlaces[] = {BiomeId::Spring,   BiomeId::Autumn, BiomeId::Moor,    BiomeId::Rainforest, BiomeId::Savanna, BiomeId::Coast,
                                      BiomeId::Alpine,   BiomeId::Volcano, BiomeId::Canyon, BiomeId::Tuscany,    BiomeId::Sakura,  BiomeId::Fjord,
                                      BiomeId::Provence, BiomeId::CoastPath, BiomeId::Winter, BiomeId::Dunes};
constexpr int kBirdPlaceCount = int(sizeof kBirdPlaces / sizeof kBirdPlaces[0]);
constexpr float kBirdStay = 150;  // seconds at each place

bool parseDemoOption(const std::string& key, const std::string& v, DemoOptions& o) {
  if (key == "--mode") o.mode = v;
  else if (key == "--seed") o.seed = unsigned(std::strtoul(v.c_str(), nullptr, 10));
  else if (key == "--biome") o.biome = v;
  else if (key == "--weather") o.weather = v;
  else if (key == "--bike") o.mtb = v == "mtb";
  else if (key == "--quality") parseQuality(v, o.quality);
  else if (key == "--view") shotViewFromKey(v, &o.view);
  else if (key == "--s") o.atSummit = v == "summit", o.s = o.atSummit ? 0.0f : float(std::atof(v.c_str()));
  else if (key == "--stage") o.stage = std::max(0, std::atoi(v.c_str()));
  else if (key == "--route") o.route = v, o.mode = "classic";
  else if (key == "--zoom") o.zoom = float(std::atof(v.c_str()));
  else if (key == "--orbit") o.orbit = float(std::atof(v.c_str()));
  else if (key == "--look") o.look = v;
  else if (key == "--grass") o.grass = v != "off", o.grassOld = v == "old";
  else if (key == "--detail") o.detail = v != "off";
  else if (key == "--trees") o.trees = v != "old";
  else if (key == "--boles") o.boles = v != "off";
  else if (key == "--short-shaders") o.shortShaders = v == "on" ? int(kShortAll) : v == "off" ? 0 : std::atoi(v.c_str());
  else if (key == "--boulders") o.boulders = v != "off";
  else if (key == "--moss") o.moss = v != "off";
  else if (key == "--detail-reach") o.detailReach = float(std::atof(v.c_str()));
  else if (key == "--detail-lod") std::sscanf(v.c_str(), "%f,%f", &o.detailNear, &o.detailLite);
  else if (key == "--flowers") o.flowers = v != "off";
  else if (key == "--grass-cull") o.grassCull = v != "off";
  else if (key == "--grass-fine") o.grassFine = v != "off";
  else if (key == "--grass-first") o.grassFirst = v != "off";
  else if (key == "--ground-reads") o.groundReadsEvery = v == "every";
  else if (key == "--wake") o.wake = v != "off";
  else if (key == "--rider-mud") {
    o.riderMud = v != "off";
    o.riderMudAmount = v == "on" || v == "off" ? -1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 1.0f);
  }
  else if (key == "--particles") o.particles = v != "off";
  else if (key == "--fauna") o.fauna = v != "off";
  else if (key == "--friend") o.companion = v == "dog" ? CompanionKind::Dog : v == "cat" ? CompanionKind::Cat : CompanionKind::None;
  else if (key == "--still") o.still = v != "off";
  else if (key == "--bird-mode") o.birdMode = v != "off";
  else if (key == "--mud") o.mud = v != "off";
  else if (key == "--lineup") o.lineup = v == "on";
  else if (key == "--walls") o.walls = v != "off";
  else if (key == "--erosion") o.erosion = v != "off";
  else if (key == "--trail") o.trailNew = v != "old";
  else if (key == "--ruts") o.ruts = v != "off";
  else if (key == "--trail-look") o.trailLook = v != "off";
  else if (key == "--placement") o.naturalPlace = v != "old";
  else if (key == "--deadwood") o.deadwood = v != "old";
  else if (key == "--grass-tone") o.grassTone = v != "old";
  else if (key == "--contact") o.contact = v != "off";
  else if (key == "--tone") o.toneFilm = v != "old";
  else if (key == "--farcover") o.farCover = v != "off";
  else if (key == "--lod-fade") o.lodFade = v != "off";
  else if (key == "--shadow-fade") o.shadowFade = v != "off";
  else if (key == "--gpu-cull") o.geoCull = geoCullFrom(v.c_str());
  else if (key == "--mesh-error") o.meshError = std::max(0.1f, float(std::atof(v.c_str())));
  else if (key == "--patch-error") o.patchError = std::max(0.1f, float(std::atof(v.c_str())));
  else if (key == "--shadow-steady") o.shadowSteady = v != "off";
  else if (key == "--soft-shadows") o.softShadows = v == "off" ? 0.0f : v == "on" ? 1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 8.0f);
  else if (key == "--cloud-beams") o.cloudBeams = v == "off" ? 0.0f : v == "on" ? 1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 8.0f);
  else if (key == "--rough-light") o.roughLight = v == "off" ? 0.0f : v == "on" ? 1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 1.5f);
  else if (key == "--bed-light") o.bedLight = v == "off" ? 0.0f : v == "on" ? 1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 4.0f);
  else if (key == "--snow-sparkle") o.snowSparkle = v == "off" ? 0.0f : v == "on" ? 1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 4.0f);
  else if (key == "--moss-shells") o.mossShells = v == "off" ? 0.0f : v == "on" ? 1.0f : std::clamp(float(std::atof(v.c_str())), 0.0f, 4.0f);
  else if (key == "--sky-light") o.skyLight = v != "off";
  else if (key == "--leaf-light") o.leafLight = v != "off";
  else if (key == "--leaves") o.leafSprays = o.leafEdges = v != "cards";
  else if (key == "--leaf-edges") o.leafEdges = v != "off";
  else if (key == "--leaf-flutter") o.leafFlutter = v != "off";
  else if (key == "--leaf-reach") o.leafReach = float(std::atof(v.c_str()));
  else if (key == "--wet-mirror") o.wetMirrors = v != "off";
  else if (key == "--light-moves") o.lightMoves = v != "off";
  else if (key == "--fronts") o.fronts = v == "off" ? 0 : v == "ahead" ? 2 : v == "behind" ? 3 : 1;
  else if (key == "--floor") o.forestFloor = v != "off";
  else if (key == "--water-chop") o.waterChop = v != "off";
  else if (key == "--water") o.realWater = v != "old";
  else if (key == "--sky-field") o.skyField = v != "off";
  else if (key == "--wind") o.oneWind = v != "old";
  else if (key == "--streams") o.streams = v != "old";
  else if (key == "--rivers") o.rivers = v != "old";
  else if (key == "--crags") o.farCrags = v != "off";
  else if (key == "--grass-reach") o.grassReach = float(std::atof(v.c_str()));
  else if (key == "--far-map-detail") o.farMapDetail = float(std::atof(v.c_str()));
  else if (key == "--near-map-detail") o.nearMapDetail = float(std::atof(v.c_str()));
  else if (key == "--lod-scale") o.lodScale = float(std::atof(v.c_str()));
  else if (key == "--probe") o.probe = v;
  else if (key == "--probe-only") o.probeOnly = v;
  else if (key == "--probe-time") o.probeTime = float(std::atof(v.c_str()));
  else return false;
  return true;
}

float resArg(const std::string& percent) {
  const float v = float(std::atof(percent.c_str()));
  return v > 0 ? std::clamp(v, 25.0f, kMostRes * 100) / 100.0f : 0.0f;
}

LaunchArgs parseLaunchArgs(const std::string& text) {
  // Words between spaces; a quoted run ("..." or '...') is one word without
  // its quotes, as a shell would give it (--probe "woods@spring;bridge@spring").
  std::vector<std::string> t;
  std::string cur;
  bool word = false;
  char quote = 0;
  for (char c : text) {
    if (quote) {
      if (c == quote) quote = 0;
      else cur += c;
    } else if (c == '"' || c == '\'') {
      quote = c, word = true;
    } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (word) t.push_back(cur), cur.clear(), word = false;
    } else cur += c, word = true;
  }
  if (word) t.push_back(cur);
  LaunchArgs a;
  for (size_t i = 0; i < t.size(); i++) {
    const std::string next = i + 1 < t.size() ? t[i + 1] : "";
    if (t[i] == "--screen") a.screen = next, i++;
    else if (t[i] == "--perf") a.perf = true;
    else if (t[i] == "--prepass") a.prepass = next != "off", i++;
    else if (t[i] == "--async") a.async = next != "off", i++;
    else if (t[i] == "--weld") a.weld = next != "off", i++;
    else if (t[i] == "--mesh-heap") a.meshesMove = next != "upload", i++;
    else if (t[i] == "--pick") a.pick = float(std::atof(next.c_str())), i++;
    else if (t[i] == "--ground") a.ground = next != "old", i++;
    else if (t[i] == "--bark") a.bark = next != "old", a.barkRelief = next == "new", i++;
    else if (t[i] == "--gi") a.gi = next != "off", i++;
    else if (t[i] == "--clouds") a.clouds = next != "old", i++;
    else if (t[i] == "--fog") a.fog = next != "old", i++;
    else if (t[i] == "--rider-look") a.riderLook = next != "old", i++;
    else if (t[i] == "--gpu-marks") a.gpuMarks = next == "off" ? 0 : next == "draws" ? 2 : 1, i++;
    else if (t[i] == "--reflect") a.reflect = next != "off", i++;
    else if (t[i] == "--fps") a.fps = std::atoi(next.c_str()) >= 45 ? 60 : 30, i++;
    else if (t[i] == "--motion-blur") a.motionBlur = next != "off", i++;
    else if (t[i] == "--upscale") a.upscale = next != "old", i++;
    else if (t[i] == "--res") a.res = resArg(next), i++;
    else if (t[i] == "--clip") a.clip = std::max(0, std::atoi(next.c_str())), i++;
    else if (t[i] == "--frames") a.frames = std::max(1, std::atoi(next.c_str())), i++;
    else if (t[i] == "--no-hud") a.hud = false;
    else if (t[i] == "--hud") a.hud = next != "off", i++;
    else if (t[i] == "--format") a.format = next, i++;
    else if (t[i] == "--warp" || t[i] == "--no-probe") {}  // (the desktop's, in a CI shots file: nothing here)
    else if (parseDemoOption(t[i], next, a.demo)) i++;
    else a.unknown.push_back(t[i]);
  }
  return a;
}

bool StageDemo::build(const DemoOptions& o, std::string* err) {
  if (o.birdMode && (o.biome.empty() || o.weather != "fair")) {
    DemoOptions b = o;
    b.weather = "fair";  // (the birds are up in sunshine)
    if (b.biome.empty()) b.biome = biomeKey(kBirdPlaces[birdPlace_]);
    return build(b, err);
  }
  o_ = o;
  // (Afresh: a clip's kept ride or clock, left from the stage before, set an
  // on/off pair off at two speeds.)
  haveKept_ = false, clock_ = 0;
  birdFor_ = 0, birdNext_ = false;
  for (int i = 0; i < kBirdPlaceCount; i++)
    if (o.biome == biomeKey(kBirdPlaces[i])) birdPlace_ = i;
  gGrassOn = o.grass;
  gGrassNew = !o.grassOld;
  gDetailOn = o.detail;
  gTreesNew = o.trees;
  gDetailBoulders = o.boulders;
  gBoles = o.boles;
  gShortShaders = o.shortShaders;
  gRockMoss = o.moss;
  if (o.detailReach > 0) gDetailReach = o.detailReach;
  if (o.detailNear > 0) gDetailNear = o.detailNear;
  if (o.detailLite > 0) gDetailLite = o.detailLite;
  gFlowersOn = o.flowers;
  gGrassCull = o.grassCull;
  gGrassFine = o.grassFine;
  gGrassFirst = o.grassFirst;
  gGroundReadsEvery = o.groundReadsEvery;
  gMudOn = o.mud;
  lineupNext_ = o.lineup;
  gWallsOn = o.walls;
  gErosion = o.erosion;
  gTrailNew = o.trailNew;
  gTrailKinds = o.probe.empty();
  gTrailLook = o.trailLook;
  gRuts = o.ruts;
  gNaturalPlace = o.naturalPlace;
  gDeadwood = o.deadwood;
  gGrassTone = o.grassTone;
  gContactShadows = o.contact;
  gToneFilm = o.toneFilm;
  gFarCover = o.farCover;
  gLodFade = o.lodFade;
  gShadowFade = o.shadowFade;
  gShadowSteady = o.shadowSteady;
  gSoftShadows = o.softShadows;
  gCloudBeams = o.cloudBeams;
  gRoughLight = o.roughLight;
  gBedLight = o.bedLight;
  gSnowSparkle = o.snowSparkle;
  gMossShells = o.mossShells;
  gGeoCull = o.geoCull;
  gPatchError = o.patchError;
  gMeshError = o.meshError;
  gForestFloor = o.forestFloor;
  gSkyLight = o.skyLight;
  gLeafLight = o.leafLight;
  gLeafSprays = o.leafSprays;
  gLeafEdgeFade = o.leafEdges;
  gLeafFlutter = o.leafFlutter;
  gTreeSpray = o.leafReach > 0 ? o.leafReach : kTreeSpray;
  gWetMirrors = o.wetMirrors;
  gLightMoves = o.lightMoves;
  gWeatherFronts = o.fronts;
  gWaterChop = o.waterChop;
  gRealWater = o.realWater;
  gSkyField = o.skyField;
  gOneWind = o.oneWind;
  gStreams = o.streams;
  gRivers = o.rivers;
  gFarCrags = o.farCrags;
  gFaunaOn = o.fauna;
  if (o.grassReach > 0) gGrassReach = o.grassReach;
  if (!o.probe.empty()) return buildProbe(o, err);
  // As cycle-trainer's Game::startFromArgs.
  static const char* modes[] = {"climb", "rolling",    "intervals", "random",    "classic", "sweetspot", "pyramid",
                                "overunders", "3030", "tempo",     "sprints", "endurance", "recovery",  "ramp",
                                "tour",       "today"};
  WorkoutSpec spec = defaultSpec(Mode::Climb);
  int card = 0;
  for (int i = 0; i < kRideCards; i++)
    if (o.mode == modes[i]) spec = defaultSpec(cardMode(i)), card = i;
  if (card == kTourCard) return buildTour(o.quality, o.view, err);  // (its own places)
  spec.seed = o.seed ? o.seed : 7;
  spec.bike = o.mtb ? 1 : 0;
  const bool today = card == kTodayCard;
  if (today) spec = todaySpec(localDay(long(std::time(nullptr))), false);
  if (!o.route.empty()) {
    // A named route (--route <id>): its own bike and country.
    spec.route = o.route;
    if (const Route* r = findRoute(o.route)) spec.bike = r->bike == Bike::Mtb ? 1 : 0;
  }
  BiomeId b;
  if (!today) spec.scenery = biomeFromKey(o.biome, &b) ? int(b) + 1 : 0;
  skipStages_ = o.stage;
  friendKind = o.companion;
  if (!build(withWeather(spec), card == kClassicCard, o.quality, o.view, err)) return false;
  trainer_.target = o.watts;
  place(o);
  if (o.still) hold = true;
  return true;
}

// A film of the trail cat's climb (--look climb): how far back the rider
// starts, and how fast they ride: time for it to get there, sit and watch.
constexpr float kFilmFrom = 40, kFilmSpeed = 5, kFilmWatts = 110;

// Where o puts the rider and the camera, on the stage already built: the
// rider at o.s (or the summit), seen through o.view, o.zoom and o.look.
// (A shot list's next picture on the same stage: shot_list.h.)
void StageDemo::place(const DemoOptions& o) {
  gRuts = o.ruts;  // (before the tracks are laid afresh here; a shot list sets it per picture)
  o_.s = o.s, o_.atSummit = o.atSummit, o_.zoom = o.zoom, o_.look = o.look, o_.view = o.view;
  o_.riderMud = o.riderMud, o_.riderMudAmount = o.riderMudAmount;
  view = o.view;
  orbit = o.orbit;  // (--orbit: a turntable's frames, tools/turntable.py)
  lookMissLogged_ = false;
  float at = o.atSummit && stage_->course.isClimb() ? stage_->course.summitAt() - 60 : o.s;
  // --look roots|logs|rockroll|ramp|rollers|rockgarden|steps|drop|northshore|whoops|tabletop|slab[:N]: the rider 20 m short of that obstacle (wherever this build placed it), so it's near and streamed.
  if (const Obstacle* ob = lookObstacle()) at = ob->at - 20;
  if (const Scenery::Oddity* od = lookOddity()) at = od->s - 20;
  // --look house[:N] / housefar[:N]: the rider on the way beside that house.
  if (const Scenery::House* h = lookHouse()) at = stage_->terrain->roadSAt(h->p.x, h->p.z);
  // --look <a model's name>[:N]: the rider a few metres before it.
  if (const Scenery::House* h = lookThing()) at = stage_->terrain->roadSAt(h->p.x, h->p.z) - 4;
  if (const Perch* p = lookPerch()) at = p->at.s - (filmsClimb() ? kFilmFrom : 7);
  if (haveKept_) ride_ = kept_, clock_ = keptClock_, haveKept_ = false;
  lookFrom_ = clock_;
  if (filmsClimb()) ride_.v = kFilmSpeed;
  ride_.s = std::clamp(at, 0.0f, std::max(0.0f, stage_->course.length - 1));
  stage_->streamNear(stage_->road.at(ride_.s).pos, 0, gfx_.streamScale);
  SettleMeshes();  // (what's near there, with its atlases in for the shot)
  primeWake();  // (a shot is of a rider who has ridden here)
  settleFriend();
}

// A picture's dog (or cat) is running, in front of where the rider is now.
void StageDemo::settleFriend() {
  if (companion_.kind() == CompanionKind::None) return;
  companion_.further = view == ShotView::Chase ? Companion::kChaseFurther : 0;
  if (const Perch* p = lookPerch()) return filmsClimb() ? companion_.goTo(*stage_, *p, ride_.s) : companion_.sitOn(*stage_, *p, ride_.s);
  companion_.place(*stage_, ride_.s, 7 + companion_.further);
  for (int i = 0; i < 90; i++) companion_.update(*stage_, ride_.s, std::max(ride_.v, 5.0f), bestAhead, 1 / 30.0f);
}

// The weather the demo's options ask for (--weather): fair unless given,
// so pictures and timings compare; "natural": the ride's own, stage by stage.
WorkoutSpec StageDemo::withWeather(WorkoutSpec s) const {
  if (o_.weather == "natural") return s;
  WeatherKind w = WeatherKind::Fair;
  weatherFromKey(o_.weather.c_str(), &w);
  s.weather = 1 + int(w);
  return s;
}

const char* const kProbeHeavy = "woods@autumn;summit@alpine;waterfall@rainforest;muddy@rainforest";

// The GPU probe's places (DemoOptions::probe), one after another.
bool StageDemo::buildProbe(const DemoOptions& o, std::string* err) {
  probeSpots_.clear();
  std::string cur;
  for (char ch : (o.probe == "heavy" ? std::string(kProbeHeavy) : o.probe) + ";") {
    if (ch != ';') {
      if (ch != '"' && ch != '\'' && !std::isspace(static_cast<unsigned char>(ch))) cur += ch;  // (stray quotes, spaces)
      continue;
    }
    if (!cur.empty()) probeSpots_.push_back(cur);
    cur.clear();
  }
  if (probeSpots_.empty()) probeSpots_.push_back("woods");
  probeSpot_ = 0;
  return buildProbeSpot(err);
}

bool StageDemo::nextProbeSpot(std::string* err) {
  if (probeSpot_ + 1 >= probeSpots_.size()) return false;
  probeSpot_++;
  return buildProbeSpot(err);
}

// How far up the way from the rider the streams' window is centred (metres).
constexpr float kStreamsAhead = 6;
// And the rivers': the river's nearest point to the way a little further on
// (as the rider sees across to it), else that place on the way.
static Vector3 riverNear(const Stage& st, float s) {
  const Vector3 p = st.road.at(s + 15).pos;
  Vector3 at = p;
  float best = 60;
  for (const Terrain::Channel& ch : st.terrain->channels()) {
    if (!ch.river) continue;
    for (const Vector3& q : ch.pts)
      if (const float d = std::hypot(q.x - p.x, q.z - p.z); d < best) best = d, at = q;
  }
  return at;
}

// One place: the scenery tour's leg for the biome, as the tour builds it
// (the first of the biome's legs with a stop of that name: the Alpine
// summit is on its road leg), and the rider a little before the stop
// (about where the tour's timed seconds of it are ridden).
bool StageDemo::buildProbeSpot(std::string* err) {
  std::string what = probeSpots_[probeSpot_], biome = o_.biome;
  const size_t atSign = what.find('@');
  if (atSign != std::string::npos) biome = what.substr(atSign + 1), what = what.substr(0, atSign);
  BiomeId b = BiomeId::Autumn;
  if (!biome.empty() && !biomeFromKey(biome, &b)) {  // (never quietly somewhere else: the report would say the wrong place)
    if (err) *err = "GPU probe: no biome \"" + biome + "\" (in \"" + probeSpots_[probeSpot_] + "\")";
    return false;
  }
  auto lower = [](std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
  };
  std::vector<const TourLeg*> legs;
  for (const TourLeg& l : tourLegs())
    if (l.biome == b) legs.push_back(&l);
  if (legs.empty()) {
    if (err) *err = "GPU probe: no scenery tour leg in the biome \"" + biome + "\"";
    return false;
  }
  TourStop at{};
  bool found = false;
  for (const TourLeg* leg : legs) {
    if (!build(withWeather(tourSpec(*leg)), false, o_.quality, o_.view, err)) return false;
    if (leg->mode == Mode::Climb && !nextStage(err)) return false;  // (as tourCourse: a col is on its second stage)
    // (The stage's stretches first: the tour's own stops are capped, and a
    // stage with much else to show leaves its woods out.)
    std::vector<TourStop> stops = tourStretches(*stage_);
    for (const TourStop& s : tourStops(*stage_)) stops.push_back(s);
    if (stops.empty()) continue;
    at = stops.back();
    for (const TourStop& s : stops)
      if (lower(s.what).find(lower(what)) != std::string::npos) {
        at = s, found = true;
        break;
      }
    // (The tour stops at two of a trail's obstacles; any other it has is found too, from 6 m before it.)
    for (const Obstacle& o : stage_->course.obstacles)
      if (!found && lower(obstacleName(o.kind)).find(lower(what)) != std::string::npos) at.s = o.at + 9, at.what = std::string(obstacleName(o.kind)) + ", close by", found = true;
    if (found) break;
  }
  loop = true;
  trainer_.target = 230;
  ride_.s = std::clamp(at.s - 15, 0.0f, std::max(0.0f, stage_->course.length - 1));
  // "stream": beside the water itself. (A tour's stop at a bridge is a good
  // 25 m short of it, and the streams are only worked out near the rider.)
  // "river": the same of a wide one (an old one, --rivers old: the tour's stop by it).
  if (lower(what) == "stream" || lower(what) == "river") {
    const bool river = lower(what) == "river";
    float best = FLT_MAX;
    for (float s = 40; s < stage_->course.length - 200; s += 2) {
      const Vector3 p = stage_->road.at(s).pos;
      for (const auto& ch : stage_->terrain->channels())
        for (const Vector3& c : ch.pts) {
          if (ch.river != river) break;
          const float d = std::hypot(p.x - c.x, p.z - c.z, 2 * (p.y - c.y));
          if (d < best) best = d, ride_.s = s - kStreamsAhead, at.what = river ? "At a wide river" : "At a stream", found = true;
        }
    }
  }
  stage_->streamNear(stage_->road.at(ride_.s).pos, 0, gfx_.streamScale);
  SettleMeshes();  // (the atlases read in before the probe times anything)
  primeWake();
  probe.start(tourLegName() + ": " + at.what + (found ? "" : " (NOT FOUND: no \"" + what + "\" on this leg, so its last stop)"), o_.probeOnly, o_.probeTime);
  return true;
}

StageDemo::~StageDemo() {
  if (behind_.joinable()) behindOff_ = true, behind_.join();
}

bool StageDemo::build(const WorkoutSpec& spec, bool classic, Quality q, ShotView v, std::string* err) {
  preloadParts();
  loadMark("models ready");
  prepare(spec, classic, q, v);
  return arrive(err);
}

void StageDemo::beginBehind(const WorkoutSpec& spec, bool classic, Quality q, ShotView v) {
  prepare(spec, classic, q, v);
  behindOff_ = false;
  std::packaged_task<std::unique_ptr<Stage>()> task([this, c = journey_->nextCourse(), density = gfx_.treeDensity, smooth = gfx_.smoothLand]() mutable {
    std::unique_ptr<Stage> s;
    try {
      quietThisThread();
      preloadParts();
      loadMark("models ready (behind the ride screen)");
      watchForCallingOff(&behindOff_);
      s = buildStage(std::move(c), 0, true, density, smooth);
      watchForCallingOff(nullptr);  // (what goes to the GPU goes whole: it is quick, and nothing's left there half done)
      s->uploadOnAllCores();
      loadMark("stage 1 upload (behind the ride screen)");
    } catch (const CalledOff&) {
      s.reset();
      loadMark("called off: a ride was picked");
    } catch (const std::exception& e) {
      s.reset();
      std::fprintf(stderr, "behind the ride screen: %s\n", e.what());
    }
    watchForCallingOff(nullptr);
    return s;
  });
  building_ = task.get_future();
  behind_ = std::thread(std::move(task));
}

bool StageDemo::behindReady() const {
  return behind_.joinable() && building_.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

bool StageDemo::finishBehind(std::string* err) {
  if (!behind_.joinable()) return false;
  behind_.join();
  return arrive(err);
}

// A new ride's settings and journey, with whatever was there before gone.
void StageDemo::prepare(const WorkoutSpec& spec, bool classic, Quality q, ShotView v) {
  spec_ = spec;
  probe = GpuProbe{};
  gLineup = lineupNext_;  // (only for the ride the launch args asked for)
  lineupNext_ = false;
  tour_ = Tour{};
  tour_.on = tourNext_;
  tourNext_ = false;
  view = v;
  gfx_ = presetFor(q);
  dropAhead();
  clearWake();
  dirt_ = RiderDirt{};  // (a new ride: clean; the next stage of one keeps what the last left)
  if (stage_) stage_->unload();
  stage_.reset();
  FreeUnloadedMeshes();
  journey_ = std::make_unique<Journey>(spec, classic);
  forkPicked_ = -1;
  // (--stage; where a route's trails divide, straight to that one of them.)
  if (journey_->route && journey_->route->divides() && skipStages_ > 0) {
    journey_->leg = std::min(skipStages_, int(journey_->route->stages.size()) - 1);
    skipStages_ = 0;
  }
  for (; skipStages_ > 0; skipStages_--) journey_->nextCourse();  // (--stage)
}

// Its first stage, built (now, or behind), and the rider on it.
bool StageDemo::arrive(std::string* err) {
  const WorkoutSpec& spec = spec_;
  if (!nextStage(err)) return false;
  {
    LoadTimer t("rider");
    rider_.load(kJerseys[jersey], spec.bike == 1 ? Bike::Mtb : Bike::Road);
  }
  bestAhead = Companion::kNoPace;
  companion_.choose(friendKind);
  trainer_ = FakeTrainer{};
  trainer_.heart = true;
  if (hasTargets(spec.mode)) trainer_.ftp = spec.ftp;
  params_ = RideParams{};
  feel = kFeelOff;
  params_.mass = spec.mass;
  params_.difficulty = float(spec.difficulty) / 100.0f;
  params_.crr = bikeCrr(stage_->course.bike);
  params_.cda = bikeCda(stage_->course.bike);
  ride_ = Ride{};
  paused = false;
  stage_->streamNear(stage_->road.at(0).pos, 0, gfx_.streamScale);
  // The plant atlases of all that (the rider's, the bike's, the friend's and
  // the start's own), in before the first frame shows them: without, they
  // come in a few frames later, and the rider is drawn blank (PR 287).
  SettleMeshes();
  return true;
}

// The journey's next stage: the one built ahead if there is one (waiting
// for it if it isn't done yet), else built here and now. Whatever of it
// isn't on the GPU yet goes up now.
bool StageDemo::nextStage(std::string* err) {
  const int index = stage_ ? stage_->index + 1 : 0;
  std::unique_ptr<Stage> next;
  if (tour_.on && index >= int(tourLegs().size())) {
    tour_.done = true;  // the last leg ridden: stay where we are
    return true;
  }
  // (With none built ahead, nothing is drawn till the next is up: this one goes first, not after. Two stages and the
  // one before them, all held at once, closed the game on the Xbox: a probe at the Alpine road's summit.)
  if (stage_ && !ahead_ && !building_.valid()) stage_->unload(), FreeUnloadedMeshes();
  if (ahead_) next = std::move(ahead_);
  else if (building_.valid()) next = building_.get();
  else if (tour_.on) next = buildStage(tourCourse(tourLegs()[size_t(index)]), index, true, gfx_.treeDensity, gfx_.smoothLand);
  else next = buildStage(journey_->nextCourse(), index, true, gfx_.treeDensity, gfx_.smoothLand);
  if (!next) {
    if (err) *err = "couldn't build the stage";
    return false;
  }
  {
    LoadTimer t("stage " + std::to_string(index + 1) + " upload (rest, every core)");
    readyWildlife(*next);  // (with the stage, so what they are painted with is in before they are drawn; done already if it was built ahead)
    next->uploadOnAllCores();
  }
  clearWake();
  if (stage_) stage_->unload();
  stage_ = std::move(next);
  fauna_.arrive(*stage_);
  if (tour_.on) tourArrive();
  return true;
}

// Forget the stage built ahead (a new ride, or the menu's).
void StageDemo::dropAhead() {
  if (behind_.joinable()) behindOff_ = true, behind_.join();
  // (The one being built ahead while riding can't be called off: let it finish.)
  if (building_.valid())
    if (std::unique_ptr<Stage> s = building_.get()) s->unload();
  if (ahead_) ahead_->unload();
  ahead_.reset();
}

// The ways on from the stage's end, where its trail divides there.
int StageDemo::forks() const { return stage_ && journey_ && !tour_.on && !loop ? int(stage_->course.plan.forks.size()) : 0; }

bool StageDemo::forkOpen() const {
  return forks() > 1 && forkPicked_ != stage_->index && !ahead_ && !building_.valid() && ride_.s > stage_->course.length - kForkFirst &&
         ride_.s < stage_->course.length - kForkLast;
}

std::vector<int> StageDemo::legs() const {
  if (!journey_ || !stage_) return {};
  std::vector<int> out = journey_->legs;  // (the stage being built ahead too)
  if (out.size() > size_t(stage_->index) + 1) out.resize(size_t(stage_->index) + 1);
  return out;
}

void StageDemo::pickFork(int i) {
  if (!forkOpen() || i < 0 || i >= forks()) return;
  journey_->leg = stage_->course.plan.forks[size_t(i)].stage;
  forkPicked_ = stage_->index;
}

// The next stage, built on a worker thread while this one is ridden, then
// sent to the GPU a slice a frame (as cycle-trainer does), so the swap at
// the end of the stage has nothing left to do.
void StageDemo::buildAhead() {
  if (loop || !journey_) return;
  if (tour_.on && stage_->index + 1 >= int(tourLegs().size())) return;  // the last leg
  if (!ahead_ && !building_.valid() && forks() > 1 && forkPicked_ != stage_->index && ride_.s < stage_->course.length - kForkLast) return;
  if (!ahead_ && !building_.valid())
    building_ = buildStageAsync(tour_.on ? tourCourse(tourLegs()[size_t(stage_->index + 1)]) : journey_->nextCourse(),
                                stage_->index + 1, gfx_.treeDensity, gfx_.smoothLand);
  if (!ahead_ && building_.valid() && building_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
    ahead_ = building_.get();
  // (A few milliseconds a frame: a stage takes seconds to go up this way,
  // and the rider is minutes from the end of the one being ridden.)
  if (ahead_ && !ahead_->uploaded) ahead_->uploadFor(kAheadUploadMs);
}

void StageDemo::advance(float dt) {
  using clk = std::chrono::steady_clock;
  auto since = [](clk::time_point t) { return std::chrono::duration<float, std::milli>(clk::now() - t).count(); };
  parts_ = {};
  clock_ += dt;
  auto t = clk::now();
  if (stage_ && o_.particles) particles_.update(*stage_, rolling(), lastEye_, dt, clock_);
  // (The wildlife's time goes in with the particles': both are a few
  // things simulated round the rider.)
  if (stage_) fauna_.update(*stage_, ride_.s, rolling().speed, lastEye_, dt);
  companion_.further = view == ShotView::Chase ? Companion::kChaseFurther : 0;
  if (stage_ && !hold && !probe.on() && !tour_.on) companion_.update(*stage_, ride_.s, paused ? 0 : ride_.v, bestAhead, dt);
  if (stage_ && o_.birdMode) birdStep(dt);
  flowStreams(dt);
  parts_.particles = since(t);
  if (paused || hold || probe.on()) return;  // (the probe, a shot list: the same view every frame)
  // (A glide down a stream: the camera goes, the rider stays, with the water
  // worked out round them.)
  if (o_.look.rfind("glide", 0) == 0) return;
  const Course& c = stage_->course;
  Trainer& tr = source ? *source : trainer_;
  ride_.step(c, filmsClimb() ? kFilmWatts : tr.watts(c, ride_), dt, params_, source ? tr.cadence() : -1);
  ride_.heartRate = float(tr.heartRate());
  feelGround(ride_.v * dt);
  if (c.bike == Bike::Mtb) dirt_.ride(dirtGround(ride_.s + rider_.wheelX(0)), ride_.v * dt, dt);
  t = clk::now();
  followWake();
  parts_.wake = since(t);
  auto stream = [&] {
    t = clk::now();
    parts_.streamVerts = stage_->streamNear(stage_->road.at(ride_.s).pos, kUploadBudget, gfx_.streamScale, true);
    parts_.stream = since(t);
  };
  auto ahead = [&] {
    t = clk::now();
    buildAhead();
    parts_.ahead = since(t);
    parts_.building = building_.valid();
  };
  if (tour_.on) {
    if (!tour_.done && (tour_.atStop += dt) >= kTourDwell) tourStep(1);
    if (!tour_.done) stream();
    ahead();
    return;
  }
  if (loop && ride_.s > c.length - 50) {
    companion_.place(*stage_, 50);
    ride_.s = 50;  // round again from the start, short of the end
  } else if (!loop && ride_.s >= c.length) {
    const float over = ride_.s - c.length;
    if (!nextStage(nullptr)) return;
    ride_.s = over;
    companion_.newStage(*stage_, ride_.s);
  }
  stream();
  ahead();
}

// The drag of the ground the rider has just rolled `metres` onto.
void StageDemo::feelGround(float metres) {
  if (feel <= kFeelOff || stage_->course.bike != Bike::Mtb) return;
  const Terrain& t = *stage_->terrain;
  const float s = ride_.s;
  const float want = feltCrr(feel, groundCrr(stage_->sound.at(s).surface, t.mudAt(s), t.poolLevelAt(s) > -1e8f));
  params_.crr = easeCrr(params_.crr, want, metres);
}

void StageDemo::scrub(float ds) {
  ride_.s = std::clamp(ride_.s + ds, 0.0f, stage_->course.length - 1);
  stage_->streamNear(stage_->road.at(ride_.s).pos, kUploadBudget, gfx_.streamScale, true);
  followWake();
}

void StageDemo::warmUp(float seconds) {
  std::optional<LoadTimer> lt;
  if (seconds >= 1) lt.emplace("warm-up");  // (not each slice of one: TrainerGame::beginBackdrop)
  // In big steps (the shot is of where the rider is, not how they got
  // there), then put them back where they were asked to be.
  const float s = ride_.s;
  for (float t = 0; t < seconds; t += 0.25f) advance(0.25f);
  ride_.s = s;
  stage_->streamNear(stage_->road.at(s).pos, 0, gfx_.streamScale);
  primeWake();
  settleFriend();
  // A whole warm-up (a shot list's, the menu's first) ends with the atlases
  // of all it streamed in; the menu's slices of one don't wait (the frames
  // read them in as they go on).
  if (seconds >= 1) SettleMeshes();
}

StageShot StageDemo::shot(int w, int h) {
  StageShot sh = stageShot(*stage_, rider_, view, ride_.s, o_.zoom, gfx_, w, h, clock_, orbit);
  if (sh.withRider) {
    // The real ride's pose (pedalling, lean), not the still one.
    sh.ride = ride_;
    // (Settled into the snow: rut.h.)
    rider_.sink = gRuts && o_.wake && o_.mtb ? RutTrail::kSettle * rutGround(*stage_, ride_.s).amount : 0;
    sh.bike = rider_.pose(stage_->road, stage_->course, ride_);
  }
  if (o_.farMapDetail >= 0) sh.tune.farMapDetail = o_.farMapDetail;
  if (o_.nearMapDetail >= 0) sh.tune.nearMapDetail = o_.nearMapDetail;
  if (o_.lodScale > 0) sh.tune.lodDistance *= o_.lodScale;
  if (probe.on()) {
    const ProbeSwitches& sw = probe.switches();
    sh.tune.shadowLand = sw.shadowLand, sh.tune.shadowScenery = sw.shadowScenery;
    sh.tune.sceneLand = sw.sceneLand, sh.tune.sceneScenery = sw.sceneScenery;
    sh.tune.grass = sw.grass;
    gGrassNew = sw.grassNew && !o_.grassOld;
    gGrassCull = sw.grassCull && o_.grassCull;
    gGrassFine = sw.grassFine && o_.grassFine;
    gGrassFirst = sw.grassFirst && o_.grassFirst;
    gGroundReadsEvery = sw.groundReadsEvery || o_.groundReadsEvery;
    gGrassUnder = sw.grassGround ? kGrassUnder : 0.0f, gGrassSheen = sw.grassGround ? kGrassSheen : 0.0f;
    sh.tune.detail = sw.detail;
    sh.tune.trees = sw.trees;
    gDetailBoulders = sw.boulders && o_.boulders;
    gBoles = sw.boles && o_.boles;
    gShortShaders = sw.shortShaders & o_.shortShaders;
    gRockMoss = sw.rockMoss && o_.moss;
    gContactShadows = sw.contact || o_.contact;
    gFarCover = sw.farCover && o_.farCover;
    gRealWater = sw.realWater && o_.realWater;
    gSkyField = sw.skyField && o_.skyField;
    gOneWind = sw.oneWind && o_.oneWind;
    gLodFade = sw.lodFade && o_.lodFade;
    gLodFadeParts = sw.lodFadeParts;
    gShadowFade = sw.shadowFade && o_.shadowFade;
    gShadowSteady = sw.shadowSteady && o_.shadowSteady;
    gSoftShadows = sw.softShadows ? o_.softShadows : 0.0f;
    gCloudBeams = sw.cloudBeams ? o_.cloudBeams : 0.0f;
    gRoughLight = sw.roughLight ? o_.roughLight : 0.0f;
    gBedLight = sw.bedLight ? o_.bedLight : 0.0f;
    gSnowSparkle = sw.snowSparkle ? o_.snowSparkle : 0.0f;
    gMossShells = sw.mossShells ? o_.mossShells : 0.0f;
    gGeoCull = sw.geoCull & o_.geoCull;
    gPatchError = sw.patchError > 0 ? sw.patchError : o_.patchError;
    gMeshError = sw.meshError > 0 ? sw.meshError : o_.meshError;
    gForestFloor = sw.forestFloor && o_.forestFloor;
    gSkyLight = sw.skyLight && o_.skyLight;
    gLeafLight = sw.leafLight && o_.leafLight;
    gLeafSprays = sw.leafSprays && o_.leafSprays;
    gLeafEdgeFade = sw.leafEdges && o_.leafEdges;
    gLeafFlutter = sw.leafFlutter && o_.leafFlutter;
    gTreeSpray = sw.leafReach > 0 ? sw.leafReach : o_.leafReach > 0 ? o_.leafReach : kTreeSpray;
    gWetMirrors = sw.wetMirrors && o_.wetMirrors;
    gDetailNear = sw.detailNear > 0 ? sw.detailNear : (o_.detailNear > 0 ? o_.detailNear : kDetailNear);
    gDetailLite = sw.detailLite > 0 ? sw.detailLite : (o_.detailLite > 0 ? o_.detailLite : kDetailLite);
    gTreeShadowLevels = sw.treeShadowLevels > 0 ? sw.treeShadowLevels : kTreeShadowLevels;
    sh.tune.flowers = sw.flowers;
    gGrassReach = sw.grassReach > 0 ? sw.grassReach : (o_.grassReach > 0 ? o_.grassReach : kGrassReach);
    sh.tune.farGroups = sw.farGroups;
    if (!sw.rider) sh.tune.drawRider = false, sh.tune.riderShadow = false;
    if (sw.nearMapDetail > 0) sh.tune.nearMapDetail = sw.nearMapDetail;
    sh.tune.lodDistance *= sw.lodScale;
  }
  sh.tune.lodFade = gLodFade;
  if (o_.look.rfind("bird:", 0) == 0 && o_.look.size() > 5 && !std::isdigit((unsigned char)o_.look[5]) && o_.look != "bird:cow" &&
      o_.look != "bird:sheep") {
    // (Every shot: the plan differs from machine to machine, a shot taken
    // a while into the ride may find the bird long gone, and the stage's
    // wildlife may be planned afresh after the first shots: primeWake.)
    bool fired = false;
    fauna_.summon(*stage_, o_.look.substr(5), ride_.s, sh.frame.cam.position, &fired);
    if (fired && summonsLogged_++ < 4) {
      int planned = 0;
      for (const auto& p : fauna_.plan()) planned += p.species == o_.look.substr(5);
      loadMark("look " + o_.look + ": summoned (" + std::to_string(planned) + " planned on the stage, rider at " + std::to_string(int(ride_.s)) + " m)");
    }
  }
  if (o_.look.rfind("running:", 0) == 0) fauna_.stir(*stage_, o_.look.substr(8), sh.frame.cam.position);
  const bool ridersView = lookPerch() && o_.look.rfind("perchnear", 0) != 0 && o_.look.rfind("climbside", 0) != 0;
  if (!o_.look.empty() && !ridersView) lookAtWater(sh);
  if (o_.birdMode && fauna_.visiting()) {
    sh.frame.cam.position = birdEye_;
    sh.frame.cam.target = birdAt_;
    sh.frame.cam.fovy = 42;
    sh.frame.shadowCentre = birdAt_;
    sh.frame.shadowExtent = 30;
  }
  if (sh.withRider && o_.wake && (!probe.on() || probe.switches().wake)) wake_.put(sh.frame, clock_);
  // The mud on him: as the ride has left him, or as asked (--rider-mud N:
  // that much of what the ground here would put on him).
  lastWet_ = sh.frame.light.wet, lastRain_ = sh.frame.light.rain;
  // (Primed with the weather now known: the shots and the probe.)
  if (dirtStale_) primeDirt();
  if (sh.withRider && stage_->course.bike == Bike::Mtb && o_.riderMud && (!probe.on() || probe.switches().riderMud)) {
    RiderDirt d = dirt_;
    if (o_.riderMudAmount >= 0) {
      if (d.amount < 0.05f) {
        RiderDirt::Ground g = dirtGround(ride_.s + rider_.wheelX(0));
        if (g.mud <= 0 && g.dust <= 0 && g.snow <= 0) g.mud = 0.7f;  // (firm clean ground: as if from the last wet stretch)
        d = RiderDirt{};
        d.ride(g, 2000, 300);
      }
      d.amount = o_.riderMudAmount;
    }
    sh.frame.riderMud = d.shade(), sh.frame.riderMudLook = d.lie();
  }
  lastEye_ = sh.frame.cam.position;
  {
    const Vector3 f = Vector3Subtract(sh.frame.cam.target, sh.frame.cam.position);
    const Vector3 rt = Vector3CrossProduct(f, {0, 1, 0});
    if (Vector3Length(rt) > 1e-4f) lastRight_ = Vector3Normalize(rt);
  }
  if (gStreams && (!probe.on() || probe.switches().streams)) sh.frame.streams = &streams_.surface(), sh.frame.rivers = &rivers_.surface();
  if (sh.withRider && o_.particles && (!probe.on() || probe.switches().particles)) particles_.put(sh.frame, lastEye_);
  return sh;
}

// --look house|housefar|houseback[:N]: the stage's Nth house (in the
// order they were placed), if any.
const Scenery::House* StageDemo::lookHouse() const {
  if (!stage_) return nullptr;
  std::string kind = o_.look;
  int n = 0;
  if (size_t c = kind.find(':'); c != std::string::npos) n = std::atoi(kind.c_str() + c + 1), kind.resize(c);
  if (kind != "house" && kind != "housefar" && kind != "houseback") return nullptr;
  const auto& hs = stage_->scenery.houses;
  if (hs.empty()) return nullptr;
  return &hs[std::min(size_t(std::max(n, 0)), hs.size() - 1)];
}

// --look <a model's name, or how it starts>[:N]: the Nth nearest to --s of
// those standing by the way (Scenery::things), if any.
const Scenery::House* StageDemo::lookThing() const {
  if (!stage_ || o_.look.empty()) return nullptr;
  std::string kind = o_.look;
  int n = 0;
  if (size_t c = kind.find(':'); c != std::string::npos) n = std::atoi(kind.c_str() + c + 1), kind.resize(c);
  for (const char* own : {"tree", "trunk", "oak", "boulder", "river", "bird", "running"})  // (looks of their own)
    if (kind == own) return nullptr;
  std::vector<const Scenery::House*> near;
  for (const Scenery::House& h : stage_->scenery.things)
    if (h.name.rfind(kind, 0) == 0) near.push_back(&h);
  if (near.empty()) return nullptr;
  const Vector3 r = stage_->road.at(o_.s).pos;
  std::sort(near.begin(), near.end(), [&](const Scenery::House* a, const Scenery::House* b) {
    return std::hypot(a->p.x - r.x, a->p.z - r.z) < std::hypot(b->p.x - r.x, b->p.z - r.z);
  });
  return near[std::min(size_t(std::max(n, 0)), near.size() - 1)];
}

// --look roots|logs|rockroll|ramp|rollers|rockgarden|steps|drop|northshore|whoops|tabletop[:N]: the stage's Nth obstacle of that kind, if any.
const Obstacle* StageDemo::lookObstacle() const {
  if (!stage_) return nullptr;
  std::string kind = o_.look;
  int n = 0;
  if (size_t c = kind.find(':'); c != std::string::npos) n = std::atoi(kind.c_str() + c + 1), kind.resize(c);
  ObstacleKind k;
  static const std::pair<const char*, ObstacleKind> kKinds[] = {
      {"roots", ObstacleKind::Roots}, {"logs", ObstacleKind::Logs}, {"rockroll", ObstacleKind::RockRoll}, {"ramp", ObstacleKind::Ladder},
      {"rollers", ObstacleKind::Rollers}, {"rockgarden", ObstacleKind::RockGarden}, {"steps", ObstacleKind::RockSteps}, {"drop", ObstacleKind::Drop},
      {"northshore", ObstacleKind::NorthShore}, {"whoops", ObstacleKind::Whoops}, {"tabletop", ObstacleKind::Tabletop}, {"slab", ObstacleKind::Slab}};
  const auto* f = std::find_if(std::begin(kKinds), std::end(kKinds), [&](const auto& q) { return kind == q.first; });
  if (f == std::end(kKinds)) return nullptr;
  k = f->second;
  for (const Obstacle& o : stage_->course.obstacles)
    if (o.kind == k && n-- == 0) return &o;
  return nullptr;
}

// --look lowtrunk|squeeze|steppingstones[:N]: the Nth of those by the trail.
const Scenery::Oddity* StageDemo::lookOddity() const {
  if (!stage_) return nullptr;
  std::string kind = o_.look;
  int n = 0;
  if (size_t c = kind.find(':'); c != std::string::npos) n = std::atoi(kind.c_str() + c + 1), kind.resize(c);
  for (const Scenery::Oddity& o : stage_->scenery.oddities)
    if (kind == (o.kind == Scenery::Oddity::LowTrunk ? "lowtrunk" : o.kind == Scenery::Oddity::Squeeze ? "squeeze" : "steppingstones") && n-- == 0) return &o;
  return nullptr;
}

// --look perch[:N] / perchnear[:N]: the Nth place past --s for the trail
// cat to climb to (perches.h). With --friend, it's sat there, the rider
// coming up to it; "near", seen from close to. --look climb[:N] /
// climbside[:N]: the same place, but it's only just setting off for it, for
// a clip (--clip) of all of it; "side", from beside the trail there.
const Perch* StageDemo::lookPerch() const {
  if (!stage_ || (o_.look.rfind("perch", 0) != 0 && !filmsClimb())) return nullptr;
  const size_t c = o_.look.find(':');
  int n = c == std::string::npos ? 0 : std::atoi(o_.look.c_str() + c + 1);
  for (const Perch& p : stage_->scenery.perches)
    if (p.at.s > o_.s && n-- == 0) return &p;
  return nullptr;
}

// --look: the camera stood on the ground near a water feature, at eye
// height, looking at it. (The shot's rider stays where they are.)
void StageDemo::lookAtWater(StageShot& sh) const {
  const Stage& st = *stage_;
  const Terrain& t = *st.terrain;
  std::string kind = o_.look;
  size_t n = 0;
  if (size_t c = kind.find(':'); c != std::string::npos) n = size_t(std::atoi(kind.c_str() + c + 1)), kind.resize(c);
  auto stand = [&](Vector3 p, float eye) { return Vector3{p.x, t.surfaceAt(p.x, p.z) + eye, p.z}; };
  Vector3 eye{}, at{};
  bool ok = false;
  if (const Perch* p = lookPerch()) {
    // (From the trail, a little before it.)
    // (A climb's from further back, clear of the rider going by.)
    const bool film = filmsClimb();
    const RoadPoint r = st.road.at(p->at.s - (film ? 2.4f : 1.6f));
    eye = stand(Vector3Add(r.pos, Vector3Scale(r.right, (p->at.off < 0 ? 1 : -1) * (film ? 1.6f : 0.2f))), film ? 1.1f : 1.3f);
    at = {p->p.x, p->p.y + 0.12f, p->p.z};
    std::printf("--look %s: at %.0f m, %.1f m off, %.2f m up\n", o_.look.c_str(), p->at.s, p->at.off, p->height);
    ok = true;
  } else if (kind == "sun") {
    // The chase camera swung round the rider to face the sun's bearing,
    // the sun a little above the frame: for the light shafts, which show
    // most looking towards it.
    const Vector3 sun = sh.frame.light.sunDir;
    const float hl = std::sqrt(sun.x * sun.x + sun.z * sun.z);
    if (hl > 0.05f) {
      const Vector3 tgt = sh.frame.cam.target, pos = sh.frame.cam.position;
      const float d = std::max(3.0f, std::sqrt((pos.x - tgt.x) * (pos.x - tgt.x) + (pos.z - tgt.z) * (pos.z - tgt.z)));
      const Vector3 h{sun.x / hl, 0, sun.z / hl};
      eye = {tgt.x - h.x * d, pos.y, tgt.z - h.z * d};
      at = {tgt.x + h.x * 20, tgt.y + 2, tgt.z + h.z * 20};
      std::printf("--look sun: eye %.1f %.1f %.1f at %.1f %.1f %.1f\n", eye.x, eye.y, eye.z, at.x, at.y, at.z);
      sh.frame.cam.position = eye;
      sh.frame.cam.target = at;
    } else {
      std::printf("--look sun: the sun is overhead\n");
    }
    return;
  }
  if (kind == "sky") {
    // The chase camera tilted up to the sky (for the clouds), turned n
    // degrees to the left of the way it was looking.
    const Vector3 tgt = sh.frame.cam.target, pos = sh.frame.cam.position;
    const float a = std::atan2(tgt.z - pos.z, tgt.x - pos.x) - float(n) * DEG2RAD;
    at = {pos.x + std::cos(a) * 100, pos.y + 30, pos.z + std::sin(a) * 100};
    sh.frame.cam.target = at;
    std::printf("--look sky: turned %d degrees, 17 degrees up\n", int(n));
    return;
  }
  if (kind == "high") {
    // Lifted N metres over the ground where the camera stands (--look
    // high:60), looking out level but a little down the way it was, for
    // the far land (with --orbit for the other sides).
    const Vector3 tgt = sh.frame.cam.target, pos = sh.frame.cam.position;
    Vector2 d = Vector2Normalize({tgt.x - pos.x, tgt.z - pos.z});
    eye = {pos.x, t.surfaceAt(pos.x, pos.z) + float(std::max<size_t>(n, 2)), pos.z};
    sh.frame.cam.position = eye;
    sh.frame.cam.target = {eye.x + d.x * 1000, eye.y - 90, eye.z + d.y * 1000};
    std::printf("--look high: %d m up\n", int(n));
    return;
  }
  if (kind == "bird" || kind == "running") {
    // A close look at a live bird (fauna.h): the nearest of a kind
    // (--look bird:robin), or the Nth (--look bird:2), from beside it,
    // a little behind and above, as a long lens would. running:<kind>: the
    // same of a herd (herds.h) put to flight.
    auto seen = fauna_.seen();
    for (const auto& g : fauna_.grazing())  // (the cows and sheep: bird:cow, bird:sheep)
      seen.push_back({g.cow ? "cow" : "sheep", g.p, g.facing, g.cow ? 2.4f : 1.3f, true});
    const std::string what = o_.look.size() > kind.size() + 1 ? o_.look.substr(kind.size() + 1) : "";
    const Fauna::Seen* pick = nullptr;
    float best = 1e30f;
    for (size_t i = 0; i < seen.size(); i++) {
      const Vector3 d = Vector3Subtract(seen[i].p, sh.frame.cam.position);
      const float dd = Vector3Length(d);
      const bool byIndex = !what.empty() && std::isdigit((unsigned char)what[0]);
      if (byIndex ? i == n : (what.empty() || seen[i].species == what)) {
        if (byIndex || dd < best) pick = &seen[i], best = dd;
      }
    }
    if (!pick) {
      std::printf("--look %s: no such bird about (%zu live)\n", o_.look.c_str(), seen.size());
      if (!lookMissLogged_) {  // (for the Xbox's spike.log: once)
        lookMissLogged_ = true;
        loadMark("look " + o_.look + ": none about (" + std::to_string(seen.size()) + " live, " + std::to_string(fauna_.plan().size()) + " planned, wildlife " +
                 (gFaunaOn ? "on" : "off") + ")");
      }
      return;
    }
    Vector3 dir = Vector3Length(pick->v) > 0.3f ? Vector3Normalize(pick->v) : Vector3{1, 0, 0};
    const Vector3 side = Vector3Normalize(Vector3CrossProduct(dir, {0, 1, 0}));
    const float back = pick->span < 0.2f ? pick->span * 6 + 0.35f : pick->span * 3.5f + 1.5f;  // (an insect: close in)
    eye = Vector3Add(pick->p, Vector3Add(Vector3Scale(side, back), Vector3Add(Vector3Scale(dir, -back * 0.5f), {0, back * 0.25f, 0})));
    eye.y = std::max(eye.y, t.surfaceAt(eye.x, eye.z) + 0.4f);
    std::printf("--look %s: a %s at %.1f %.1f %.1f\n", o_.look.c_str(), pick->species.c_str(), pick->p.x, pick->p.y, pick->p.z);
    sh.frame.cam.position = eye;
    sh.frame.cam.target = pick->p;
    sh.frame.cam.fovy = 40;
    sh.frame.shadowCentre = pick->p;
    sh.frame.shadowExtent = 60;
    return;
  }
  const auto& falls = st.scenery.falls;
  if (kind == "fall" && !falls.empty()) {
    // From downstream of the pool, a little to one side, looking up at its foot.
    const auto& f = falls[std::min(n, falls.size() - 1)];
    const Vector3 across{-f.dir.z, 0, f.dir.x};
    eye = stand(Vector3Add(f.foot, Vector3Add(Vector3Scale(f.dir, 13), Vector3Scale(across, 5))), 1.7f);
    at = {f.foot.x, f.foot.y + 2.0f, f.foot.z};
    ok = true;
  } else if (kind == "foot" && !falls.empty()) {
    // Close to where it lands: a few metres off the pool, low down.
    const auto& f = falls[std::min(n, falls.size() - 1)];
    const Vector3 across{-f.dir.z, 0, f.dir.x};
    eye = stand(Vector3Add(f.foot, Vector3Add(Vector3Scale(f.dir, 6.5f), Vector3Scale(across, 2.5f))), 1.4f);
    at = {f.foot.x, f.foot.y + 0.8f, f.foot.z};
    ok = true;
  } else if (kind == "crossing" && !t.fallPlans.empty()) {
    // Where a brook crosses the road or trail: from the side, downstream
    // of it and up a little, looking across at the crossing, so the dip
    // through a ford (or a culvert's head wall) shows in profile.
    const auto& f = t.fallPlans[std::min(n, t.fallPlans.size() - 1)];
    const RoadPoint c = st.road.at(f.roadS);
    const Vector3 back = Vector3Scale(c.forward, -4.0f), side = Vector3Scale(c.right, -f.side * 7.5f);
    eye = stand(Vector3Add(c.pos, Vector3Add(side, back)), 2.0f);
    at = Vector3Add(c.pos, Vector3{0, 0.2f, 0});
    ok = true;
  } else if (kind == "brook" && !falls.empty()) {
    // Beside its brook near the road, looking back up it to the pool and
    // the fall. (The line starts in the pool, under the fall.)
    const auto& f = falls[std::min(n, falls.size() - 1)];
    const auto& line = f.streams.front();
    if (line.size() > 4) {
      const Vector3 a = line[line.size() * 3 / 4], b = line[line.size() / 4];
      Vector3 d = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
      eye = stand(Vector3Add(a, Vector3{-d.z * 2.5f, 0, d.x * 2.5f}), 1.6f);
      at = stand(b, 0.3f);
      ok = true;
    }
  } else if (kind == "gully" && !t.form.bridges.empty()) {
    // Down in the gully below the bridge, looking up the stream at it.
    const Bridge& b = t.form.bridges[std::min(n, t.form.bridges.size() - 1)];
    eye = stand(Vector3Add(b.centre, Vector3Add(Vector3Scale(b.dir, 30), Vector3{-b.dir.z * 2.0f, 0, b.dir.x * 2.0f})), 1.7f);
    at = stand(b.centre, 1.0f);
    ok = true;
  } else if ((kind == "stream" || kind == "bank" || kind == "glide" || kind == "riverbank" || kind == "riverglide") && !t.channels().empty()) {
    // The stream nearest the rider: "stream", looked down on from the trail
    // as a rider does crossing it, N metres on down it; "bank", from beside
    // it N metres down, looking back up it; "glide", for a clip (--clip,
    // with --still on), carried slowly down it just over the water, from N
    // metres up. (--s: near enough for the water to be worked out,
    // stream_sim.h.) "riverbank", "riverglide": the same of the wide river
    // nearest.
    const bool river = kind.rfind("river", 0) == 0, glide = kind == "glide" || kind == "riverglide";
    const Vector3 r = st.road.at(ride_.s).pos;
    const Terrain::Channel* ch = nullptr;
    size_t near = 0;
    float best = river ? 80 : 40;
    for (const Terrain::Channel& c : t.channels())
      for (size_t i = 0; c.river == river && i < c.pts.size(); i++)
        if (const float d = std::hypot(c.pts[i].x - r.x, c.pts[i].z - r.z); d < best) best = d, ch = &c, near = i;
    if (ch && ch->pts.size() > 2) {
      auto along = [&](float want) {
        size_t i = near;
        for (float g = 0; g < want && i + 2 < ch->pts.size(); i++) g += Vector3Distance(ch->pts[i], ch->pts[i + 1]);
        return i;
      };
      const float down = n ? float(n) : 7.0f;
      const size_t i = along(down);
      if (glide) {
        // Where it is `m` metres on from the nearest point, a couple of metres' bends rounded off.
        auto on = [&](float m) {
          Vector3 sum{};
          for (int k = -4; k <= 4; k++) {
            float left = m + 0.5f * float(k);
            size_t j = near;
            const int way = left < 0 ? -1 : 1;
            Vector3 q = ch->pts[j];
            for (left = std::fabs(left); left > 0 && (way < 0 ? j > 0 : j + 1 < ch->pts.size()); j = size_t(int(j) + way)) {
              const Vector3 to = ch->pts[size_t(int(j) + way)];
              const float l = std::max(Vector3Distance(ch->pts[j], to), 1e-3f);
              q = Vector3Lerp(ch->pts[j], to, std::min(1.0f, left / l));
              left -= l;
            }
            sum = Vector3Add(sum, Vector3Scale(q, 1.0f / 9));
          }
          return sum;
        };
        // (Held, for a still: where it sets off from.)
        const float m = (hold ? 0.0f : clock_ - lookFrom_) * 0.8f - float(n ? n : 8);
        eye = Vector3Add(on(m), {0, 1.25f, 0}), at = on(m + 4.5f);
      } else if (kind == "stream") {
        eye = Vector3Add(r, {0, 1.6f, 0}), at = ch->pts[i];
      } else {
        const Vector3 d = Vector3Normalize({ch->pts[i + 1].x - ch->pts[i].x, 0, ch->pts[i + 1].z - ch->pts[i].z});
        const float out = ch->half[i] + 0.5f;
        eye = stand(Vector3Add(ch->pts[i], {-d.z * out, 0, d.x * out}), 1.4f), at = ch->pts[along(std::max(0.0f, down - 5))];
      }
      std::printf("--look %s: the stream %.1f m from the trail\n", o_.look.c_str(), best);
      ok = true;
    }
  } else if (kind == "riverfly" && !t.form.rivers.empty()) {
    // For a clip: over the wide river abreast of the rider, going along it as
    // fast as they ride, its water as new as when they first come to it.
    auto over = [&](float s) {
      Vector3 sum{};
      constexpr int kOver = 80;  // (over 20 m each way, the furthest counting least: where the nearest point leaps, it glides)
      for (int k = -kOver; k <= kOver; k++) {
        const Vector3 p = st.road.at(s + 0.25f * float(k)).pos;
        Vector3 near = p;
        float best = FLT_MAX;
        for (const River& r : t.form.rivers)
          for (size_t i = 0; i + 1 < r.path.size(); i++) {
            // (The nearest point along it, not its nearest corner: that went in jerks.)
            const Vector3 a = r.path[i], e = Vector3Subtract(r.path[i + 1], a);
            const float u = std::clamp(((p.x - a.x) * e.x + (p.z - a.z) * e.z) / std::max(e.x * e.x + e.z * e.z, 1e-6f), 0.0f, 1.0f);
            const Vector3 q = Vector3Add(a, Vector3Scale(e, u));
            if (const float d = std::hypot(q.x - p.x, q.z - p.z); d < best) best = d, near = q;
          }
        sum = Vector3Add(sum, Vector3Scale(near, (1 + std::cos(PI * float(k) / kOver)) / (2 * kOver)));
      }
      return sum;
    };
    eye = Vector3Add(over(ride_.s), {0, 3, 0}), at = over(ride_.s + 16);
    ok = true;
  } else if (kind == "puddle") {
    // On the trail a few metres short of a puddle in its mud (core/mud.h),
    // low, looking along it: for what it mirrors.
    size_t seen = 0;
    bool inPool = false;
    for (float s = std::max(st.road.first(), 0.0f); s < st.road.last() && !ok; s += 0.5f) {
      // (Not under a boardwalk: on the trail's own mud.)
      bool pool = t.poolLevelAt(s) > -1e8f;
      for (float b : st.scenery.boards)
        if (std::fabs(b - s) < 6.0f) pool = false;
      if (pool && !inPool && seen++ == n) {
        const RoadPoint back = st.road.at(s - 6);
        eye = Vector3Add(back.pos, Vector3{0, 1.3f, 0});
        at = Vector3Add(st.road.at(s + 4).pos, Vector3{0, 0.2f, 0});
        ok = true;
      }
      inPool = pool;
    }
  } else if (kind == "boulder" && !st.scenery.detail.boulders.empty()) {
    // A big boulder beside the way (scenery.cpp rocksToDetail), the nth
    // along it: from the way, a few metres off, eye height, looking at it.
    // (Counted out from the rider: the scenery's full detail is round them, and
    // a boulder far along the way stood among far stand-ins, flat-shaded lumps.)
    std::vector<Vector4> bs = st.scenery.detail.boulders;
    const Vector3 rider = sh.frame.cam.target;
    std::sort(bs.begin(), bs.end(), [&](const Vector4& p, const Vector4& q) {
      return std::hypot(p.x - rider.x, p.z - rider.z) < std::hypot(q.x - rider.x, q.z - rider.z);
    });
    const Vector4 b = bs[std::min(n, bs.size() - 1)];
    const RoadPoint r = st.road.at(st.terrain->roadSAt(b.x, b.z));
    Vector3 d = Vector3Normalize({b.x - r.pos.x, 0, b.z - r.pos.z});
    const float back = 2.2f + b.w * 1.1f;
    eye = stand({b.x - d.x * back - r.forward.x * 1.5f, 0, b.z - d.z * back - r.forward.z * 1.5f}, 1.6f);
    at = {b.x, b.y + 0.3f * b.w * 0.4f, b.z};
    ok = true;
  } else if (kind == "river" && !t.form.rivers.empty()) {
    // On the trail's bank, looking along the water from abreast of the rider
    // (--s): the same spot with the rivers new or old.
    const River& r = t.form.rivers[std::min(n, t.form.rivers.size() - 1)];
    if (r.path.size() > 8) {
      const Vector3 me = st.road.at(ride_.s).pos;
      size_t i = 0;
      for (size_t k = 0; k + 6 < r.path.size(); k++)
        if (Vector3Distance(r.path[k], me) < Vector3Distance(r.path[i], me)) i = k;
      const Vector3 a = r.path[i], b = r.path[i + 6], d = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
      const float out = (d.x * (me.z - a.z) - d.z * (me.x - a.x) < 0 ? -1.0f : 1.0f) * (r.half + 3);
      eye = stand(Vector3Add(a, Vector3{-d.z * out, 0, d.x * out}), 1.7f);
      at = b;
      ok = true;
    }
  }
  if (const Obstacle* ob = lookObstacle()) {
    // A trail obstacle (--look roots|logs|rockroll|ramp|rollers|rockgarden|steps|drop|northshore|whoops|tabletop[:N]): from the trail 5 m before
    // it, a little to the left, at a standing eye height, looking along it.
    const RoadPoint a = st.road.at(ob->at - 5), m = st.road.at(ob->at + ob->length * 0.5f);
    eye = stand(Vector3Add(a.pos, Vector3Scale(a.right, -0.8f)), 1.8f);
    at = Vector3Add(m.pos, Vector3{0, 0.2f, 0});
    std::printf("--look %s: obstacle at %.0f m\n", kind.c_str(), ob->at);
    ok = true;
  }
  if (const Scenery::Oddity* od = lookOddity()) {
    // Along the trail from 8 m before it, at a standing eye height.
    const RoadPoint a = st.road.at(od->s - 8), m = st.road.at(od->s);
    eye = stand(Vector3Add(a.pos, Vector3Scale(a.right, -0.4f)), 1.7f);
    at = Vector3Add(m.pos, Vector3{0, od->kind == Scenery::Oddity::LowTrunk ? 1.6f : 0.6f, 0});
    std::printf("--look %s: at %.0f m\n", kind.c_str(), od->s);
    ok = true;
  }
  if (const Scenery::House* h = lookHouse()) {
    // A house (--look house:N): three-quarters on to its front from 13 m
    // off at a standing eye height (housefar: from 30 m; houseback: its
    // back and far gable, from 13 m), looking at its middle.
    const Vector3 fwd{std::sin(h->yaw), 0, std::cos(h->yaw)}, rt{fwd.z, 0, -fwd.x};
    const float d = kind == "housefar" ? 30.0f : 13.0f, k = kind == "houseback" ? -1.0f : 1.0f;
    const Vector3 off = Vector3Add(Vector3Scale(fwd, k * d * 0.82f), Vector3Scale(rt, d * 0.57f));
    eye = stand(Vector3Add(h->p, off), 1.7f);
    at = {h->p.x, h->p.y + 3.2f, h->p.z};
    std::printf("--look %s: %s at %.0f %.0f\n", kind.c_str(), h->name.c_str(), h->p.x, h->p.z);
    ok = true;
  }
  const auto& lu = st.scenery.lineup;
  if ((kind == "tree" || kind == "trunk") && !lu.empty()) {
    // The tree line-up's tree N (--lineup on): the whole tree side on, from
    // across the trail and far enough back to fit it in; or its trunk, from
    // a few metres off, at eye height.
    const auto& tr = lu[std::min(n, lu.size() - 1)];
    const RoadPoint rp = st.road.at(tr.s);
    const Vector3 out = Vector3Scale(rp.right, -tr.side);  // from the tree towards the trail
    if (kind == "tree") {
      const float d = tr.height * 1.15f + 3;
      eye = stand(Vector3Add(tr.p, Vector3Scale(out, d)), 1.7f);
      at = {tr.p.x, tr.p.y + tr.height * 0.5f, tr.p.z};
    } else {
      eye = stand(Vector3Add(tr.p, Vector3Scale(out, tr.girth + 2.5f)), 1.6f);
      at = {tr.p.x, tr.p.y + 1.4f, tr.p.z};
    }
    std::printf("--look %s: %s at %.0f m\n", kind.c_str(), tr.name.c_str(), tr.s);
    ok = true;
  }
  if (kind == "oak" && !st.scenery.treeLayer.spots.empty()) {
    // The Nth nearest of the instanced trees to the rider, from ten metres
    // off on the rider's side, eye height, looking up into its crown.
    std::vector<Vector4> near = st.scenery.treeLayer.spots;
    const Vector3 r = sh.frame.cam.target;
    std::sort(near.begin(), near.end(), [&](const Vector4& a, const Vector4& b) {
      return std::hypot(a.x - r.x, a.z - r.z) < std::hypot(b.x - r.x, b.z - r.z);
    });
    const Vector4 tr = near[std::min(n, near.size() - 1)];
    Vector3 d{tr.x - r.x, 0, tr.z - r.z};
    const float len = std::hypot(d.x, d.z);
    d = len > 0.1f ? Vector3{d.x / len, 0, d.z / len} : Vector3{1, 0, 0};
    eye = stand({tr.x - d.x * 10, 0, tr.z - d.z * 10}, 1.7f);
    at = {tr.x, tr.y + tr.w * 0.5f, tr.z};
    ok = true;
  }
  if (!ok && !kind.empty()) {
    // Any model by its name (--look lantern:N, bramble_:N): the Nth nearest
    // to the rider, from a few times its size off on the way's side, at a
    // rider's eye height.
    if (const Scenery::House* thing = lookThing()) {
      const Scenery::House& h = *thing;
      const RoadPoint rp = st.road.at(t.roadSAt(h.p.x, h.p.z));
      const float size = partSize(h.name), back = std::clamp(size * 1.3f + 0.8f, 2.0f, 12.0f);
      Vector3 d{rp.pos.x - h.p.x, 0, rp.pos.z - h.p.z};
      const float len = std::hypot(d.x, d.z);
      d = len > 0.5f ? Vector3Scale(d, 1 / len) : Vector3{0, 0, 0};
      // (From beside it and before it along the way, as a rider coming up sees it.)
      const Vector3 from = Vector3Normalize(Vector3Add(d, Vector3Scale(rp.forward, -1.1f)));
      eye = stand(Vector3Add(h.p, Vector3Scale(from, back)), 1.6f);
      at = {h.p.x, h.p.y + partHeight(h.name) * 0.45f, h.p.z};
      std::printf("--look %s: %s at %.0f m\n", o_.look.c_str(), h.name.c_str(), t.roadSAt(h.p.x, h.p.z));
      ok = true;
    }
  }
  if (!ok) {
    std::printf("--look %s: nothing like that on this stage\n", o_.look.c_str());
    return;
  }
  std::printf("--look %s: eye %.1f %.1f %.1f at %.1f %.1f %.1f\n", o_.look.c_str(), eye.x, eye.y, eye.z, at.x, at.y, at.z);
  sh.frame.cam.position = eye;
  sh.frame.cam.target = at;
  sh.frame.cam.fovy = kind == "oak" ? 75 : 55;
  sh.frame.shadowCentre = at;
  sh.frame.shadowExtent = 120;
}

void StageDemo::draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj) {
  if (pass == Pass::Shadow && probe.on() && !probe.switches().shadows) return;
  drawStage(*stage_, out, pass, viewProj, camViewProj, sh.frame.cam, sh.viewRadius, clock_,
            sh.withRider ? &rider_ : nullptr, &sh.ride, sh.bike, "auto", sh.tune, {});
  // The tyre tracks: flat on the trail, so in the scene only (no shadow of their own).
  if (pass == Pass::Scene && o_.wake && (!probe.on() || probe.switches().tracks)) tracks_.draw(out, sh.frame.cam.position, camViewProj);
  if (pass == Pass::Scene && o_.wake && (!probe.on() || probe.switches().ruts)) ruts_.draw(out, sh.frame.cam.position, camViewProj);
  // The wildlife: in the scene, and (as the rider) in the near shadow maps
  // drawn every frame.
  const bool shadow = pass == Pass::Shadow;
  if ((!probe.on() || probe.switches().fauna) && (!shadow || (out.castRider && !out.farShadowMap)))
    fauna_.draw(out, shadow, sh.frame.cam.position, camViewProj);
  if (!tour_.on && !o_.birdMode && (!shadow || (out.castRider && !out.farShadowMap)))
    companion_.draw(out, shadow, sh.frame.cam.position, camViewProj);
}

// --- the rider's mark on the world (wake.h) ----------------------------------

void StageDemo::followWake() {
  if (!stage_) return;
  const Road& road = stage_->road;
  const float front = ride_.s + rider_.wheelX(1), rear = ride_.s + rider_.wheelX(0);
  wake_.follow(road.at(front).pos, road.at(rear).pos, clock_);
  if (o_.wake) tracks_.follow(*stage_, front), ruts_.follow(*stage_, front);
}

void StageDemo::birdStep(float dt) {
  if (birdNext_) return;
  if (!fauna_.visiting()) {
    // A still camera low on the trail itself a little ahead of the rider
    // (out of the picture), looking on along it: where the trail runs
    // straightest with the fewest trunks and rocks in the way.
    const Stage& st = *stage_;
    float bestS = ride_.s + 14, bestCost = 1e30f;
    for (float cs = ride_.s + 10; cs < std::min(ride_.s + 260, st.course.length - 20); cs += 4) {
      const RoadPoint rp = st.road.at(cs);
      const Vector3 at = rp.pos, f = rp.forward;
      float cost = 0;
      // (The trail bending away hides the view along it.)
      const Vector3 f2 = st.road.at(cs + 10).forward;
      cost += (1 - Vector3DotProduct(f, f2)) * 400;
      auto inView = [&](Vector2 q, float r, float weight) {
        const float dx = q.x - at.x, dz = q.y - at.z;
        const float along = dx * f.x + dz * f.z;
        if (along < -1 || along > 14) return;
        const float across = std::fabs(dx * f.z - dz * f.x);
        if (across - r < std::max(0.6f, along * 0.75f)) cost += weight * (along < 3 ? 4.0f : 1.0f) * (1 + r);
      };
      for (const auto& tr : st.scenery.trees) inView({tr.pos.x, tr.pos.z}, tr.girth, 10);
      for (const Vector4& q : st.scenery.scatter) inView({q.x, q.y}, q.z, q.z > 0.4f ? 3.0f : 0.5f);
      if (cost < bestCost) bestCost = cost, bestS = cs;
    }
    const RoadPoint rp = st.road.at(bestS);
    Vector3 eye = rp.pos;
    eye.y = st.terrain->surfaceAt(eye.x, eye.z) + 0.6f;
    Vector3 fwd = rp.forward;
    if (!fauna_.startVisits(st, eye, fwd)) {
      birdNext_ = true;  // (no small birds here)
      return;
    }
    birdEye_ = eye;
    birdAt_ = Vector3Add(eye, Vector3Scale(fwd, 10));
    birdAt_.y = st.terrain->surfaceAt(birdAt_.x, birdAt_.z) + 0.35f;  // (a little down: the birds on the ground)
    if (birdFor_ <= 0) birdFor_ = kBirdStay;
  }
  birdFor_ -= dt;
  if (birdFor_ <= 0) birdNext_ = true;
}

DemoOptions StageDemo::nextBirdOptions() {
  DemoOptions o = o_;
  if (++birdPlace_ >= kBirdPlaceCount) birdPlace_ = 0, birdRound_++;
  o.biome = biomeKey(kBirdPlaces[birdPlace_]);
  o.seed = unsigned(3 + birdPlace_ * 7 + birdRound_ * 101);
  o.s = 400;
  o.look.clear();
  o.weather = "fair";
  return o;
}

// What the ground under the rear wheel at s puts on the rider (rider_dirt.h):
// what the particles there are made of (Particles::kickAt), in the trail's
// own colour; a soaked trail that would be dusty dry is mud instead.
RiderDirt::Ground StageDemo::dirtGround(float s) const {
  RiderDirt::Ground g;
  const Particles::Kick k = Particles::kickAt(*stage_, s);
  const TrackGround tg = trackGround(*stage_, s);
  g.mud = k.mud, g.dust = std::max(k.dust, k.sand), g.snow = k.snow, g.splash = k.splash, g.puddle = k.puddle;
  if (tg.depth > 0) g.tint = tg.tint;
  g.rain = lastRain_, g.soaked = lastWet_;
  if (tg.depth > 0 && g.snow <= 0 && k.sand <= 0) g.mud = std::max(g.mud, 0.6f * lastWet_ * tg.depth);
  return g;
}

// As if he had ridden the stage to here (not more than the last 1.2 km of it).
void StageDemo::primeDirt() {
  dirtStale_ = false;
  dirt_ = RiderDirt{};
  if (!stage_ || stage_->course.bike != Bike::Mtb) return;
  const float step = 4, rear = rider_.wheelX(0);
  for (float s = std::max(0.0f, ride_.s - 1200); s < ride_.s; s += step) dirt_.ride(dirtGround(s + rear), step, step / 6.0f);
}

// The streams near the rider, a little on from where they were: the
// window centred up the way, where they are looking, and the wheels in it.
void StageDemo::flowStreams(float dt) {
  if (!stage_ || !gStreams) {
    streams_.clear(), rivers_.clear();
    return;
  }
  if (probe.on() && !probe.switches().streams) return;  // ("streams as before": not worked out either)
  const Particles::Rolling b = rolling();
  StreamPush wheels[2];
  for (int k = 0; k < 2; k++) {
    const RoadPoint rp = stage_->road.at(k ? b.front : b.rear);
    wheels[k] = {rp.pos, Vector3Scale(rp.forward, probe.on() || hold ? 0.0f : b.speed), 0.13f};
  }
  streams_.update(*stage_, stage_->road.at(ride_.s + kStreamsAhead).pos, wheels, 2, dt);
  if (hold && o_.look == "riverfly") return;  // (sets off with the river's water as it starts)
  rivers_.update(*stage_, riverNear(*stage_, ride_.s), nullptr, 0, dt);
}

void StageDemo::primeWake() {
  if (!stage_) return;
  if (gStreams) streams_.settle(*stage_, stage_->road.at(ride_.s + kStreamsAhead).pos), rivers_.settle(*stage_, riverNear(*stage_, ride_.s), o_.look == "riverfly" ? 0.0f : 20.0f);
  dirtStale_ = true;  // (primeDirt at the next shot, when the weather on the ground is known)
  wake_.prime(*stage_, ride_.s, std::max(ride_.v, 6.0f), clock_, rider_.wheelX(1), rider_.wheelX(0));
  if (o_.wake) {
    tracks_.prime(*stage_, ride_.s - 80, ride_.s + rider_.wheelX(1));
    ruts_.follow(*stage_, ride_.s + rider_.wheelX(1), true);
    ruts_.startAt(ride_.s - 80);
  }
  if (o_.particles) {
    // (The camera isn't placed yet: about where the chase camera will be.)
    const RoadPoint rp = stage_->road.at(ride_.s - 5);
    lastEye_ = Vector3Add(rp.pos, Vector3{0, 2, 0});
    Particles::Rolling b = rolling();
    b.speed = std::max(b.speed, 6.0f);  // (as the wake: as if riding)
    particles_.warm(*stage_, b, lastEye_, clock_);
  }
  {
    // Planned afresh first: a warm-up ride to here (StageDemo::warmUp) has
    // already flushed and passed what's about, and a shot should find the
    // place as a rider would arriving.
    fauna_.arrive(*stage_);
    const RoadPoint rp = stage_->road.at(ride_.s - 5);
    fauna_.warm(*stage_, ride_.s, Vector3Add(rp.pos, Vector3{0, 2, 0}));
  }
}

Particles::Rolling StageDemo::rolling() const {
  Particles::Rolling b;
  b.front = ride_.s + rider_.wheelX(1), b.rear = ride_.s + rider_.wheelX(0);
  // (The probe holds the rider still: as if riding on, to time it.)
  b.speed = probe.on() ? 7.0f : paused ? 0.0f : std::max(ride_.v, 0.0f);
  b.on = true;
  return b;
}

void StageDemo::clearWake() {
  wake_.clear();
  tracks_.clear();
  ruts_.clear();
  particles_.clear();
  streams_.clear(), rivers_.clear();  // (its thread reads the stage: before that goes)
  fauna_.clear();
}

// The tour: each leg a stage of its own, built ahead as on a ride.
bool StageDemo::buildTour(Quality q, ShotView v, std::string* err) {
  // As a ride of the first leg's spec, but every stage the tour's own.
  tourNext_ = true;
  if (!build(tourSpec(tourLegs().front()), false, q, v, err)) return false;
  loop = false;
  trainer_.target = 230;
  tourGo();  // (the ride was reset after the stage arrived)
  return true;
}

std::string StageDemo::tourLegName() const {
  if (!stage_) return "";
  const Course& c = stage_->course;
  return std::string(biome(c.biome).name) + (c.bike == Bike::Mtb ? "" : " (road bike)");
}

void StageDemo::tourArrive() {
  const Course& c = stage_->course;
  rider_.load(kJerseys[jersey], c.bike);
  params_.crr = bikeCrr(c.bike);
  params_.cda = bikeCda(c.bike);
  tour_.stops = tourStops(*stage_, &tour_.shown);
  tour_.stop = 0;
  tourGo();
}

void StageDemo::tourGo() {
  tour_.atStop = 0;
  tour_.frameMs.clear(), tour_.gpuMs.clear();
  tour_.changed++;
  ride_.s = std::clamp(tour_.stops[size_t(tour_.stop)].s - kTourLead, 0.0f, stage_->course.length - 1);
  ride_.v = std::max(ride_.v, 5.0f);  // rolling, not from a standstill
  stage_->streamNear(stage_->road.at(ride_.s).pos, 0, gfx_.streamScale);
  SettleMeshes();  // (a jump: what's near the stop drawn whole from its first frame)
}

void StageDemo::tourSum() {
  if (tour_.frameMs.empty()) return;
  tour_.timings.push_back({tourLegName(), tour_.stops[size_t(tour_.stop)].what, benchStats(tour_.frameMs, tour_.gpuMs)});
  tour_.frameMs.clear(), tour_.gpuMs.clear();
}

void StageDemo::tourEnd() {
  if (!tour_.on || tour_.done) return;
  tourSum();
  tour_.done = true;
}

void StageDemo::tourStep(int dir) {
  if (!tour_.on || tour_.done) return;
  tourSum();
  tour_.stop += dir;
  if (tour_.stop < 0) tour_.stop = 0;
  if (tour_.stop < int(tour_.stops.size())) return tourGo();
  // On to the next leg (or the end).
  nextStage(nullptr);
}

void StageDemo::tourFrame(float frameMs, float gpuMs) {
  // From a second in, past the jump's own streaming.
  if (!tour_.on || tour_.done || paused || tour_.atStop < 1) return;
  tour_.frameMs.push_back(frameMs);
  if (gpuMs >= 0) tour_.gpuMs.push_back(gpuMs);
}

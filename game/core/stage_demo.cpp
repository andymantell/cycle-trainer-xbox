#include "stage_demo.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "biome.h"
#include "meshes.h"
#include "profile.h"
#include "stage_draw.h"

const char* const kDemoOptionNames[] = {"--mode", "--seed", "--biome", "--bike", "--quality",
                                        "--view", "--s",    "--zoom",  nullptr};

bool parseDemoOption(const std::string& key, const std::string& v, DemoOptions& o) {
  if (key == "--mode") o.mode = v;
  else if (key == "--seed") o.seed = unsigned(std::strtoul(v.c_str(), nullptr, 10));
  else if (key == "--biome") o.biome = v;
  else if (key == "--bike") o.mtb = v == "mtb";
  else if (key == "--quality") parseQuality(v, o.quality);
  else if (key == "--view") shotViewFromKey(v, &o.view);
  else if (key == "--s") o.s = float(std::atof(v.c_str()));
  else if (key == "--zoom") o.zoom = float(std::atof(v.c_str()));
  else return false;
  return true;
}

LaunchArgs parseLaunchArgs(const std::string& text) {
  std::vector<std::string> t;
  std::string cur;
  for (char c : text) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      if (!cur.empty()) t.push_back(cur), cur.clear();
    } else cur += c;
  }
  if (!cur.empty()) t.push_back(cur);
  LaunchArgs a;
  for (size_t i = 0; i < t.size(); i++) {
    const std::string next = i + 1 < t.size() ? t[i + 1] : "";
    if (t[i] == "--screen") a.screen = next, i++;
    else if (t[i] == "--perf") a.perf = true;
    else if (parseDemoOption(t[i], next, a.demo)) i++;
    else a.unknown.push_back(t[i]);
  }
  return a;
}

bool StageDemo::build(const DemoOptions& o, std::string* err) {
  o_ = o;
  // As cycle-trainer's Game::startFromArgs.
  static const char* modes[] = {"climb", "rolling",    "intervals", "random",    "classic", "sweetspot", "pyramid",
                                "overunders", "3030", "tempo",     "sprints", "endurance", "recovery",  "ramp",
                                "tour"};
  WorkoutSpec spec = defaultSpec(Mode::Climb);
  int card = 0;
  for (int i = 0; i < kRideCards; i++)
    if (o.mode == modes[i]) spec = defaultSpec(cardMode(i)), card = i;
  if (card == kTourCard) return buildTour(o.quality, o.view, err);  // (its own places)
  spec.seed = o.seed ? o.seed : 7;
  spec.bike = o.mtb ? 1 : 0;
  BiomeId b;
  spec.scenery = biomeFromKey(o.biome, &b) ? int(b) + 1 : 0;
  if (!build(spec, card == kClassicCard, o.quality, o.view, err)) return false;
  trainer_.target = o.watts;
  ride_.s = std::clamp(o.s, 0.0f, std::max(0.0f, stage_->course.length - 1));
  stage_->streamNear(stage_->road.at(ride_.s).pos, 0, gfx_.streamScale);
  return true;
}

bool StageDemo::build(const WorkoutSpec& spec, bool classic, Quality q, ShotView v, std::string* err) {
  tour_ = Tour{};
  tour_.on = tourNext_;
  tourNext_ = false;
  view = v;
  gfx_ = presetFor(q);
  preloadParts();
  dropAhead();
  if (stage_) stage_->unload();
  stage_.reset();
  journey_ = std::make_unique<Journey>(spec, classic);
  if (!nextStage(err)) return false;
  rider_.load(kJerseys[0], spec.bike == 1 ? Bike::Mtb : Bike::Road);
  trainer_ = FakeTrainer{};
  trainer_.heart = true;
  if (hasTargets(spec.mode)) trainer_.ftp = spec.ftp;
  params_ = RideParams{};
  params_.mass = spec.mass;
  params_.difficulty = float(spec.difficulty) / 100.0f;
  params_.crr = bikeCrr(stage_->course.bike);
  params_.cda = bikeCda(stage_->course.bike);
  ride_ = Ride{};
  paused = false;
  stage_->streamNear(stage_->road.at(0).pos, 0, gfx_.streamScale);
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
  if (ahead_) next = std::move(ahead_);
  else if (building_.valid()) next = building_.get();
  else if (tour_.on) next = buildStage(tourCourse(tourLegs()[size_t(index)]), index, true, gfx_.treeDensity, gfx_.smoothLand);
  else next = buildStage(journey_->nextCourse(), index, true, gfx_.treeDensity, gfx_.smoothLand);
  if (!next) {
    if (err) *err = "couldn't build the stage";
    return false;
  }
  next->upload();
  if (stage_) stage_->unload();
  stage_ = std::move(next);
  if (tour_.on) tourArrive();
  return true;
}

// Forget the stage built ahead (a new ride, or the menu's).
void StageDemo::dropAhead() {
  if (building_.valid()) building_.get();  // can't cancel it: let it finish
  if (ahead_) ahead_->unload();
  ahead_.reset();
}

// The next stage, built on a worker thread while this one is ridden, then
// sent to the GPU a slice a frame (as cycle-trainer does), so the swap at
// the end of the stage has nothing left to do.
void StageDemo::buildAhead() {
  if (loop || !journey_) return;
  if (tour_.on && stage_->index + 1 >= int(tourLegs().size())) return;  // the last leg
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
  clock_ += dt;
  if (paused) return;
  const Course& c = stage_->course;
  Trainer& t = source ? *source : trainer_;
  ride_.step(c, t.watts(c, ride_), dt, params_, source ? t.cadence() : -1);
  ride_.heartRate = float(t.heartRate());
  if (tour_.on) {
    if (!tour_.done && (tour_.atStop += dt) >= kTourDwell) tourStep(1);
    if (!tour_.done) stage_->streamNear(stage_->road.at(ride_.s).pos, kUploadBudget, gfx_.streamScale);
    buildAhead();
    return;
  }
  if (loop && ride_.s > c.length - 50) {
    ride_.s = 50;  // round again from the start, short of the end
  } else if (!loop && ride_.s >= c.length) {
    const float over = ride_.s - c.length;
    if (!nextStage(nullptr)) return;
    ride_.s = over;
  }
  stage_->streamNear(stage_->road.at(ride_.s).pos, kUploadBudget, gfx_.streamScale);
  buildAhead();
}

void StageDemo::scrub(float ds) {
  ride_.s = std::clamp(ride_.s + ds, 0.0f, stage_->course.length - 1);
  stage_->streamNear(stage_->road.at(ride_.s).pos, kUploadBudget, gfx_.streamScale);
}

void StageDemo::warmUp(float seconds) {
  // In big steps (the shot is of where the rider is, not how they got
  // there), then put them back where they were asked to be.
  const float s = ride_.s;
  for (float t = 0; t < seconds; t += 0.25f) advance(0.25f);
  ride_.s = s;
  stage_->streamNear(stage_->road.at(s).pos, 0, gfx_.streamScale);
}

StageShot StageDemo::shot(int w, int h) {
  StageShot sh = stageShot(*stage_, rider_, view, ride_.s, o_.zoom, gfx_, w, h, clock_, orbit);
  if (sh.withRider) {
    // The real ride's pose (pedalling, lean), not the still one.
    sh.ride = ride_;
    sh.bike = rider_.pose(stage_->road, stage_->course, ride_);
  }
  return sh;
}

void StageDemo::draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj) {
  drawStage(*stage_, out, pass, viewProj, camViewProj, sh.frame.cam, sh.viewRadius, clock_,
            sh.withRider ? &rider_ : nullptr, &sh.ride, sh.bike, "auto", sh.tune, {});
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
  rider_.load(kJerseys[0], c.bike);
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

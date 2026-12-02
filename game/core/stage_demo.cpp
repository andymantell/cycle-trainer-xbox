#include "stage_demo.h"

#include <algorithm>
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

bool StageDemo::build(const DemoOptions& o, std::string* err) {
  o_ = o;
  view = o.view;
  gfx_ = presetFor(o.quality);
  // As cycle-trainer's Game::startFromArgs.
  static const char* modes[] = {"climb", "rolling",    "intervals", "random",    "classic", "sweetspot", "pyramid",
                                "overunders", "3030", "tempo",     "sprints", "endurance", "recovery",  "ramp"};
  WorkoutSpec spec = defaultSpec(Mode::Climb);
  int card = 0;
  for (int i = 0; i < kRideCards; i++)
    if (o.mode == modes[i]) spec = defaultSpec(cardMode(i)), card = i;
  spec.seed = o.seed ? o.seed : 7;
  spec.bike = o.mtb ? 1 : 0;
  BiomeId b;
  spec.scenery = biomeFromKey(o.biome, &b) ? int(b) + 1 : 0;

  preloadParts();
  Journey j(spec, card == kClassicCard);
  stage_ = buildStage(j.nextCourse(), 0, true, gfx_.treeDensity);
  if (!stage_) {
    if (err) *err = "couldn't build the stage";
    return false;
  }
  stage_->upload();
  rider_.load(kJerseys[0], o.mtb ? Bike::Mtb : Bike::Road);
  trainer_.target = o.watts;
  trainer_.heart = true;
  params_.crr = bikeCrr(stage_->course.bike);
  params_.cda = bikeCda(stage_->course.bike);
  ride_ = Ride{};
  ride_.s = std::clamp(o.s, 0.0f, std::max(0.0f, stage_->course.length - 1));
  stage_->streamNear(stage_->road.at(ride_.s).pos, 0, gfx_.streamScale);
  return true;
}

void StageDemo::advance(float dt) {
  clock_ += dt;
  const Course& c = stage_->course;
  ride_.step(c, trainer_.watts(c, ride_), dt, params_);
  ride_.heartRate = float(trainer_.heartRate());
  // Round again from the start, short of the stage's end.
  if (ride_.s > c.length - 50) ride_.s = 50;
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
  StageShot sh = stageShot(*stage_, rider_, view, ride_.s, o_.zoom, gfx_, w, h, clock_);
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

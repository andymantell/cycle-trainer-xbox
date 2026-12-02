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
  s_ = std::clamp(o.s, 0.0f, std::max(0.0f, stage_->course.length - 1));
  stage_->streamNear(stage_->road.at(s_).pos, 0, gfx_.streamScale);
  return true;
}

void StageDemo::advance(float dt) {
  clock_ += dt;
  s_ += o_.speed * dt;
  // Round again from the start, short of the stage's end.
  if (s_ > stage_->course.length - 50) s_ = 50;
  stage_->streamNear(stage_->road.at(s_).pos, kUploadBudget, gfx_.streamScale);
}

StageShot StageDemo::shot(int w, int h) { return stageShot(*stage_, rider_, view, s_, o_.zoom, gfx_, w, h, clock_); }

void StageDemo::draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj) {
  drawStage(*stage_, out, pass, viewProj, camViewProj, sh.frame.cam, sh.viewRadius, clock_,
            sh.withRider ? &rider_ : nullptr, &sh.ride, sh.bike, "auto", sh.tune, {});
}

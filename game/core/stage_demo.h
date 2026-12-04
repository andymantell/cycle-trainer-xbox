// A stage to look at before there's a game round it (G2): the hosts build
// one the way cycle-trainer's --shot does (the climb, seed 7, unless told
// otherwise) and ride along it on the fake trainer, so the renderer can be
// seen and checked on the desktop, in CI and on the Xbox.
#pragma once
#include <future>
#include <memory>
#include <string>

#include "graphics.h"
#include "ride.h"
#include "rider.h"
#include "stage.h"
#include "stage_view.h"

struct DemoOptions {
  std::string mode = "climb";  // as cycle-trainer's --mode
  unsigned seed = 7;
  std::string biome;  // a biome key (biome.h); empty: the course's own
  bool mtb = false;
  Quality quality = Quality::Medium;
  ShotView view = ShotView::Chase;
  float s = 600;  // where the rider is along the stage, metres
  float zoom = 1;
  float watts = 240;  // what the fake trainer rides at
};

// Reads one option (and its value) the hosts share: --mode --seed --biome
// --bike road|mtb --quality --view --s --zoom. false if it isn't one.
bool parseDemoOption(const std::string& key, const std::string& value, DemoOptions& o);
extern const char* const kDemoOptionNames[];  // the keys above, null ended

class StageDemo {
 public:
  // CPU, then all of it to the GPU (through the mesh backend in place).
  bool build(const DemoOptions& o, std::string* err);
  // A ride of this spec (the ride screen's): its first stage.
  bool build(const WorkoutSpec& spec, bool classic, Quality q, ShotView v, std::string* err);
  // Ride on by dt seconds: onto the journey's next stage at the end of
  // one (or, with loop set, round this one again).
  void advance(float dt);
  bool loop = false;  // set before the first advance: a ride builds the next stage ahead
  bool paused = false;  // the ride stands still (the world's clock runs on)
  // The frame at the rider's place: picture size w x h.
  StageShot shot(int w, int h);
  void draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj);

  const GraphicsPreset& preset() const { return gfx_; }
  Stage& stage() { return *stage_; }
  const Stage& stage() const { return *stage_; }
  float s() const { return ride_.s; }
  float clock() const { return clock_; }
  const Ride& ride() const { return ride_; }
  FakeTrainer& trainer() { return trainer_; }
  // Where the power comes from: null for the fake trainer (trainer()).
  Trainer* source = nullptr;
  RideParams& params() { return params_; }
  int stageIndex() const { return stage_ ? stage_->index : 0; }
  bool hasStage() const { return bool(stage_); }
  // Ride a stretch before the first frame, so the numbers have settled.
  void warmUp(float seconds);
  ShotView view = ShotView::Chase;
  // Inspecting: move the rider ds metres along the road (within the
  // stage), and the camera turned this many degrees round them.
  void scrub(float ds);
  float orbit = 0;

 private:
  DemoOptions o_;
  GraphicsPreset gfx_;
  std::unique_ptr<Journey> journey_;
  std::future<std::unique_ptr<Stage>> building_;  // the next stage, on a worker thread
  std::unique_ptr<Stage> ahead_;                   // and once built, going up to the GPU
  bool nextStage(std::string* err);
  void buildAhead();
  void dropAhead();
  std::unique_ptr<Stage> stage_;
  Rider rider_;
  FakeTrainer trainer_;
  RideParams params_;
  Ride ride_;
  float clock_ = 0;
};

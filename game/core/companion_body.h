// How the trail dog or cat (companion.h) moves its body: which of its
// model's poses it is in, and how it gets from one to the next, so that it
// never jumps from one to another.
//
// All its poses (tools/animals/build_companions.py) are one mesh on the GPU,
// drawn as a mix of up to four of them (SceneSink::drawMorph):
//   - its gaits, walk, trot and gallop, with a stride made halfway between
//     each and the next. It slides along those as its pace changes, so its
//     feet change over one after another.
//   - lines of poses from standing to sitting, to looking round, and through
//     a jump, that it goes along at its own speed, there and back.
//   - round on the spot, step by step, the paw that's down staying put.
// They all meet where it stands. Into and out of a stride it fades, over a
// fraction of a second.
#pragma once
#include "rl.h"
#include "scene.h"

// The poses of one animal, by their number in the set.
struct CompanionPoses {
  Mesh set{};
  struct Run {
    int first = 0, n = 0;
  };
  Run gait[5];        // walk, walk-trot, trot, trot-gallop, gallop
  Run turn[2];        // round to the left, to the right
  Run sit, look, leap;  // from standing (their first) on; the jump ends standing too
  int stand = 0, sat = 0;
  int left[2] = {0, 0}, right[2] = {0, 0};  // sat, its head half round and all the way
  int tail = 0;       // sat, the tip of its tail the other way
  int count = 0;
};

// What it's like to move.
struct CompanionPace {
  float walkStride, trotStride, runStride;  // m a stride, as the models are made
  float trotFrom, runFrom;                  // m/s
  float top;                                // m/s, flat out
};

class CompanionBody {
 public:
  static constexpr float kTurnStep = 50 * DEG2RAD;  // round, each stride (build_companions.py TURN)
  static constexpr float kHeadRound = 84 * DEG2RAD;  // how far round its head goes, sat (HEAD_ROUND)

  enum class Act { Go, Stand, Look, Sit, Turn };
  void snap(Act a);  // like that at once (Stand or Sit)
  // dt seconds on, meaning to do that. pace: m/s over the ground (Go);
  // round: radians turned in dt, + to its right (Turn).
  void step(const CompanionPoses& p, const CompanionPace& b, Act a, float pace, float round, float dt);
  // Sat: its head turned this far, radians, + to its right.
  void lookTo(float yaw) { headGoal_ = yaw; }
  // A jump, from where it stands or runs: 0 standing, 1 crouched, 2 off, 5
  // its forefeet down, 6 landed, 7 standing. Whether it could begin (it may
  // have a stride to finish first); after 5, step() does the rest.
  bool leap(const CompanionPoses& p, float at, float dt);
  static constexpr float kCrouched = 1, kDown = 5;

  bool going() const { return cur_.kind == Clip::Cycle; }
  bool standing() const { return cur_.kind == Clip::Track && cur_.u <= 0 && fade_ <= 0; }  // still, on its feet, ready for anything
  bool sat() const { return cur_.kind == Clip::Track && cur_.line == Sitting && cur_.u >= 0.5f; }
  bool sitting() const { return cur_.kind == Clip::Track && cur_.line == Sitting && cur_.u > 0; }  // sat, or on its way down or up
  bool looking() const { return cur_.kind == Clip::Track && cur_.line == Looking && cur_.u > 0.1f; }
  bool turning() const { return cur_.kind == Clip::Turning; }
  bool leaping() const { return cur_.kind == Clip::Track && cur_.line == Leaping; }
  float gait() const { return cur_.g; }   // 0 walk, 2 trot, 4 gallop
  float goal() const { return goal_; }
  float head() const { return head_ * kHeadRound; }
  // What to draw. wanted: how many poses it would take (never over four).
  PoseMix mix(const CompanionPoses& p, int* wanted = nullptr) const;

 private:
  enum Line { Sitting, Looking, Leaping };
  struct Clip {
    enum Kind { Cycle, Turning, Track } kind = Track;
    float g = 0, phase = 0;  // Cycle: which gait, and where through the stride; Turning: the phase
    int way = 0;             // Turning: 0 left, 1 right
    Line line = Sitting;     // Track
    float u = 0;             // along it: 0 standing .. 1 there; Leaping: as leap()
  };
  Clip cur_, from_;
  float fade_ = 0, fadeFor_ = 1;  // seconds of the fade from from_ to cur_ left, of so many
  float goal_ = 0;                // the gait it's changing to
  float head_ = 0, headGoal_ = 0;  // -1 left .. 1 right
  float tail_ = 0, idle_ = 0;     // the tip's flick; seconds sat
  void fadeTo(const Clip& c, float secs);
  bool settled(float dt);  // whether a fade can begin
  static void add(const CompanionPoses& p, const Clip& c, float w, float* weights);
};

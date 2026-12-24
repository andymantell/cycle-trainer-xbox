// What the bike throws up and what the wind brings down (Andy, 2026-12-07:
// "a world that reacts"): dust off dry trails, mud flicked off the rear
// tyre, powder snow and sand, spray through a ford, leaves kicked up off a
// woodland floor; and around the camera, leaves (autumn woods) or blossom
// (cherry blossom valley) drifting down on the wind.
//
// Simulated here on the CPU (a few hundred at a time: far less than a
// millisecond), drawn by the renderer as squares facing the camera
// (particle_vs/ps), lit as the world is, after the water.
#pragma once
#include <cstdint>
#include <random>
#include <vector>

#include "rl.h"
#include "scene.h"

struct Stage;

class Particles {
 public:
  // What the bike is doing this frame: where its wheels touch the ground
  // (course distances), how fast it goes, and whether it's a mountain bike
  // on a trail (a road bike throws nothing up but spray).
  struct Rolling {
    float front = 0, rear = 0;  // course distances of the wheels
    float speed = 0;            // m/s
    bool on = false;            // false: no bike (an overview shot)
  };
  void update(const Stage& st, const Rolling& bike, Vector3 eye, float dt, float clock);
  // A couple of seconds' worth at once (shots and the probe start still).
  void warm(const Stage& st, const Rolling& bike, Vector3 eye, float clock);
  void clear() { live_.clear(), out_.clear(); }
  // Into the frame, furthest from the eye first.
  void put(FrameView& f, Vector3 eye);

  int count() const { return int(live_.size()); }
  static constexpr int kMax = 3000;  // (renderer.cpp's buffer holds this many)

  // What the trail at the rear wheel gives off (tests): 0 none.
  struct Kick {
    float dust = 0, mud = 0, snow = 0, sand = 0, splash = 0, leaves = 0;
    float waterY = -1e9f;  // the water's level, with splash
    bool puddle = false;   // the splash is a muddy puddle's (Terrain::poolLevelAt), not a stream's
  };
  static Kick kickAt(const Stage& st, float s);

 private:
  enum Kind : uint8_t { kPuff = 0, kFleck = 1, kLeaf = 2 };
  struct P {
    Vector3 pos, vel;
    float age = 0, life = 1;
    float size0 = 0.1f, size1 = 0.1f;
    float alpha = 1;
    Color col{};
    Kind kind = kPuff;
    float rot = 0, spin = 0;    // in the picture; a leaf's turn and how fast
    float flip = 0, flipRate = 0;  // a leaf's tumble (its width = |cos flip|)
    float drag = 1;             // per second, towards the air's own motion
    float gravity = 0;          // m/s^2 down (puffs: a little lift instead)
    float wet = 0;
    bool settle = false;        // lies on the ground once it lands (leaves), else gone
    float rest = 0;             // how long it has lain
  };
  std::vector<P> live_;
  std::vector<ParticleInstance> out_;
  std::mt19937 rng_{1234};
  float owed_[8] = {};  // fractions of a particle owed to each emitter
  float u() { return std::uniform_real_distribution<float>(0, 1)(rng_); }
  float r(float a, float b) { return a + (b - a) * u(); }
  int take(int emitter, float rate, float dt);
  void emitBike(const Stage& st, const Rolling& bike, float dt);
  void emitAmbient(const Stage& st, Vector3 eye, float dt, float clock);
  WindNow wind_;  // the stage's now (wind.h), as of the last update
  void step(const Stage& st, Vector3 eye, float dt, float clock);
};

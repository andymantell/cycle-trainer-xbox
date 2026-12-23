// Wildlife that lives (Andy, 2026-12-08: "animal life would be fantastic",
// with no other people): birds that soar, wheel past in flocks, flit
// across the trail and burst up from the ground as the rider comes near,
// each stage's own kinds, as they really live there.
//
// A stage's wildlife is planned when the rider arrives on it (arrive()): a
// list of encounters along the course, each where its kind would really be
// (songbirds by the woods and hedges, grouse on open moor, a heron at the
// water's edge, buzzards over open country in fair weather). Each comes to
// life as the rider nears it, is simulated on the CPU (tens at a time:
// a fraction of a millisecond) and goes again once it's out of sight.
//
// The birds are models made in Blender (tools/animals/build_birds.py), a
// model a frame of the wingbeat ("bird_crow_f0" .. "_f7") plus held poses
// ("_glide", "_fold", "_stand"), each a textured mesh drawn where the bird
// is, as the rider is. The mammals the same: "mam_roedeer_r0" .. a stride
// of their run, and "_graze", "_alert", "_sit". A kind whose models aren't
// there is left out. (The larger ones, and the herds: herds.h.)
#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "course.h"
#include "herds.h"
#include "rl.h"

struct Stage;
class SceneSink;

// Off for an A/B timing (--fauna off), read at draw and update time.
extern bool gFaunaOn;

// What an encounter is.
enum class FaunaRole : uint8_t {
  Soar,   // a raptor (or vultures, gulls, ravens) circling on a thermal, high over open ground
  Flock,  // a flock flying over and across the line: rooks, choughs, gulls
  Cross,  // a small bird flitting across the trail ahead, low, in bounding flight
  Flush,  // a bird on the ground near the line bursts up as the rider comes near and flies off
  Hawk,   // swallows hunting low over open ground, swooping round and across
  Wade,   // a heron standing at the water's edge, which lifts off slowly as the rider comes
  Bolt,   // deer (or hares, antelope) grazing off the line: look up, then bound away
  Dart,   // a rabbit, squirrel or marmot by the trail: dashes for cover as the rider comes
  Flutter,  // butterflies over the flowers by the trail, dragonflies hawking by the water
  Visit,    // bird mode: a small bird flying in by a still camera, hopping about, off again
};

// The poses of the larger animals a stage has, sent to the GPU now, on this
// thread (the one building the stage), not when the rider arrives on it.
void readyWildlife(const Stage& st);

class Fauna {
 public:
  // A new stage: its encounters planned (from its biome, the places along
  // it and its weather) and the models of its kinds sent to the GPU.
  void arrive(const Stage& st);
  void clear();
  // The rider at course distance s, going at speed (m/s); the camera at eye.
  void update(const Stage& st, float s, float speed, Vector3 eye, float dt);
  // As if the rider had ridden up to s a few seconds ago (shots, the probe).
  void warm(const Stage& st, float s, Vector3 eye);
  // Into a pass: the scene, or a shadow map (shadow: only those near the eye).
  void draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const;

  // What was heard since the last call, each from where it was: an
  // animal's call ("crow", "raven", "buzzard", "chough", "macaw", "gull",
  // "pheasant", "heron", "roedeer", "guineafowl", "blackbird") or wings
  // clattering up ("wings": a pigeon or pheasant, "wings2": a covey).
  struct Heard {
    const char* call;
    Vector3 p;
    float rate;  // pitch, about 1 (a bigger bird a little lower)
  };
  std::vector<Heard> takeHeard() {
    std::vector<Heard> h;
    h.swap(heard_);
    return h;
  }

  int live() const { return int(birds_.size()); }
  int planned() const { return int(events_.size()); }
  // What was planned, for the tests: (role, species name, course distance).
  struct Planned {
    FaunaRole role;
    std::string species;
    float s;
  };
  std::vector<Planned> plan() const;
  // Where each live bird is, its kind, its wingspan and the way it's going (shots: --look bird).
  struct Seen {
    std::string species;
    Vector3 p, v;
    float span;
    bool mammal;
  };
  std::vector<Seen> seen() const;
  // The live cows and sheep: where each is, which way it faces (unit, flat), its pose.
  struct Grazing {
    Vector3 p, facing;
    int pose;
    bool cow;
  };
  std::vector<Grazing> grazing() const;
  const Herds& herds() const { return herds_; }  // the live herds of deer, zebra and the rest
  // The nearest herd of a kind to p, put to flight (--look running:zebra).
  bool stir(const Stage& st, const std::string& kind, Vector3 p) { return herds_.stir(st, kind, p); }
  // For a close look (--look bird:<kind>): if none of that kind is about,
  // bring to life the nearest planned encounter with it, ahead of s if
  // there is one, wherever the rider is. False if none is planned.
  // Bird mode (StageDemo): the kinds planned on this stage worth watching
  // fly (birds, and butterflies; not the ground animals, nor the songbirds
  // that only flit across the trail), and putting up
  // those of a kind still sitting.
  std::vector<std::string> watchable() const;
  void rouse(const std::string& species);
  // Bird mode, round a still camera at ground level (cam, looking along
  // fwd): small birds of the place fly in across the view, land and hop
  // about in front of it, and fly off; butterflies come and go. False if
  // the place has none.
  bool startVisits(const Stage& st, Vector3 cam, Vector3 fwd);
  int visitors() const;
  bool visiting() const { return visits_; }
  // (fired: set if it had to bring one to life.)
  bool summon(const Stage& st, const std::string& species, float s, Vector3 eye, bool* fired = nullptr);

  // The model-space transform of a bird flying along fwd (unit), banked by
  // roll (radians, + to its right), scaled, at pos: its head (+X in the
  // model) along fwd. (Public for the tests.)
  static Matrix orient(Vector3 pos, Vector3 fwd, float roll, float scale);

 private:
  struct Event {
    float s = 0;
    FaunaRole role = FaunaRole::Soar;
    int sp = 0;     // species, an index into the species table
    int side = 1;   // +1 right of the line, -1 left
    int count = 1;  // birds in it
    unsigned seed = 0;
    bool fired = false;
    bool alarmed = false;  // one of a herd has run: the rest go too
    bool heard = false;    // its take-off (or alarm) has been heard
    bool summoned = false; // brought to life for a close look: kept however far off
  };
  struct Bird {
    int sp = 0;
    int ev = -1;
    FaunaRole role = FaunaRole::Soar;
    int state = 0;  // the role's own (0: waiting or the first phase)
    Vector3 p{}, v{};
    Vector3 heading{1, 0, 0};  // facing, when still
    float phase = 0;      // through the wingbeat, 0..1 a beat
    float t = 0;          // seconds in this state
    float age = 0;
    float roll = 0;       // banked, radians
    float scale = 1;
    bool flapping = true;
    float flapFor = 0;    // seconds of flapping (or gliding) left before switching
    // The role's own: a thermal's centre and turn, a flight's ends.
    Vector3 c{}, a{}, b{};
    float r = 0, w = 0, ang = 0, alt = 0, speed = 0;
    Vector3 off{};        // a flock member's place in the flock
    float callIn = 0;     // seconds to its next call (those that call as they fly)
  };
  // The cows and sheep in the pastures by the line (Scenery::grazers),
  // going about their grazing: a step on now and then, a turn, a look up
  // at the rider going by.
  struct Grazer {
    int model = 0;     // index into the stock models (fauna.cpp)
    bool cow = false;
    int pose = 0;      // 0 grazing, 1 standing, 2 lying, 3 walking (cows)
    Vector3 p{};
    float yaw = 0, want = 0, scale = 1;
    float next = 0;    // seconds till it does something else
    bool watching = false;
  };
  std::vector<Grazer> grazers_;
  Herds herds_;
  // The windmills' sails (Scenery::mills), turning steadily in the breeze.
  struct Mill {
    Vector3 hub;
    float yaw, scale, turn;
  };
  std::vector<Mill> mills_;
  // Bird mode's visits: on, where the camera is and looks, the kinds, the
  // time till the next comes in, and the event they all belong to.
  bool visits_ = false;
  Vector3 visitCam_{}, visitFwd_{};
  std::vector<int> visitBirds_, visitFlies_;
  float visitIn_ = 0;
  int visitEv_ = -1;
  void visitArrive(const Stage& st);
  void stepGrazer(const Stage& st, Grazer& g, Vector3 rider, float dt);
  std::vector<Event> events_;
  std::vector<Bird> birds_;
  std::vector<Heard> heard_;
  void hear(const char* call, Vector3 p, float rate = 1) {
    if (heard_.size() < 8) heard_.push_back({call, p, rate});
  }
  void startled(const Bird& b);  // the sound of it taking off or raising the alarm
  std::mt19937 rng_{77};
  BiomeId biome_ = BiomeId::Alpine;
  bool ready_ = false;

  float u() { return std::uniform_real_distribution<float>(0, 1)(rng_); }
  float r(float a, float b) { return a + (b - a) * u(); }
  void fire(const Stage& st, int e, Vector3 eye);
  void step(const Stage& st, Bird& b, float s, float speed, Vector3 eye, float dt);
};

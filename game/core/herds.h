// The larger animals, alive: deer, sika, reindeer and the savanna's herds,
// and the deer and antelope met by the way (fauna.h's Bolt encounters).
// They graze, a step on now and then, a look round; watch the rider coming,
// all heads up; and if the line goes by too near them they move off
// together, away from it, stop at a distance, look back, and graze on.
//
// Each kind is one mesh on the GPU holding every pose of it (heads down,
// head coming up, looking, a stride of the walk, a stride of the run:
// tools/animals/build_mammals.py, "mam_zebra_graze" and so on), drawn
// between two of them (SceneSink::drawMorph), so that it moves smoothly
// however slowly it goes, and its feet keep pace with the ground.
#pragma once
#include <map>
#include <random>
#include <string>
#include <vector>

#include "rl.h"

struct Stage;
class SceneSink;

// A kind's poses, by their number in the set.
struct PoseSet {
  Mesh set{};
  int graze = 0, grazes = 0;  // heads down: the middle one, and variants of it
  int up = 0, ups = 0;        // the head on its way up from grazing
  int alert = -1;
  int walk = 0, walks = 0;    // a stride
  int run = 0, runs = 0;      // (none: it never runs)
  int walkIn = 0, runIn = 0;  // the frame of each most like standing: where it starts
  float reach = 1, tall = 1;  // how far out from its place any pose goes, and how high
  bool ok() const { return set.vertexCount > 0; }
};
// The kind's set, sent to the GPU the first time it's asked for and kept
// (about a megabyte). On any thread.
const PoseSet& poseSet(const std::string& kind);

enum class Gait { Graze, Look, Walk, Run };

// Where an animal is between two poses, and how it gets to the next.
struct Posed {
  int a = 0, b = 0;
  float t = 0;        // from a to b, 0..1
  float hold = 0;     // seconds to stay as it is (grazing)
  void start(const PoseSet& s, bool up);
  // dt seconds on, wanting to be at `gait`, having gone `metres` over the
  // ground (a stride of the walk covers walkStride, of the run runStride).
  void step(const PoseSet& s, Gait gait, float dt, float metres, float walkStride, float runStride, bool hurry, std::mt19937& rng);
  float blend(const PoseSet& s) const;  // t, eased in and out of a held pose
  bool striding(const PoseSet& s) const { return b >= s.walk && b < s.run + s.runs; }
};

// A test for the Xbox (--herds off|plain|noshadow|on, per picture): not drawn;
// in the first of its two poses, by the world's own pipelines; between them,
// but in no shadow map; all of it.
enum class HerdDraw { Off, Plain, NoShadow, On };
inline HerdDraw gHerdDraw = HerdDraw::On;

class Herds {
 public:
  void clear();
  // Its herds (Scenery::beasts), and what they walk round (Scenery::standing).
  void arrive(const Stage& st);
  static bool knows(const std::string& kind);  // whether there is such a kind, with its models
  struct Place {
    Vector3 p;
    float yaw, scale;
    bool up;
    std::string kind;  // (empty: the herd's)
  };
  // One more herd (an encounter), its own number `tag` (>= 0) to drop it by.
  void add(const std::string& kind, const std::vector<Place>& places, int tag);
  void drop(int tag);
  bool has(const std::string& kind) const;
  void update(const Stage& st, Vector3 rider, float speed, Vector3 eye, float dt);
  void draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const;

  enum class Mood { Calm, Watch, Go, Back };
  struct Seen {
    std::string kind;
    Vector3 p, v;
    Vector3 facing;
    float span;
    int herd;
    Mood mood;
    bool grazing;
  };
  std::vector<Seen> seen() const;
  // The herd of this kind nearest to p sent off as if the rider had come up to it (--look running:zebra).
  bool stir(const Stage& st, const std::string& kind, Vector3 p);
  // Herds that have just taken fright: the kind and where.
  std::vector<std::pair<std::string, Vector3>> takeStarted() {
    std::vector<std::pair<std::string, Vector3>> s;
    s.swap(started_);
    return s;
  }

 private:
  struct Beast {
    int kind = 0;
    Posed pose;
    Vector3 p{};
    float yaw = 0, scale = 1;  // (yaw as place(): +X turned to (cos, 0, -sin))
    float pitch = 0;
    float speed = 0;
    int doing = 0;        // 0 grazing, 1 looking up, 2 walking to `to`, 3 off (going the herd's way)
    float next = 0;       // seconds till it does something else (or till it does what the herd does)
    Vector3 to{};
    float left = 0;       // metres still to go
    float steer = 0, steerIn = 0;  // the way it has picked (yaw), and when it next looks again
    float clear = 99;     // metres it has clear ahead of it that way
    float lift = 0;       // metres off the ground (leaping a wall)
  };
  struct Herd {
    std::vector<Beast> beasts;
    Vector3 home{};
    float roam = 10;      // how far from home they graze
    Mood mood = Mood::Calm;
    float t = 0;          // seconds in it
    float wary = 1;       // of its kind's distances: how close they let the rider come
    float ignore = 0;     // seconds they've got used to someone standing about
    Vector3 way{};        // off, away from the line
    int tag = -1;
  };
  std::vector<Herd> herds_;
  std::vector<std::pair<std::string, Vector3>> started_;
  std::mt19937 rng_{5};
  std::map<std::pair<int, int>, std::vector<Vector3>> standing_;
  float half_ = 1;  // half the line's width

  float r(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng_); }
  bool blocked(const Stage& st, float x, float z, float girth, float slope, const Vector3* from = nullptr, bool leap = false) const;
  bool wet(const Stage& st, Vector3 p) const;
  void place(const Stage& st, Beast& b, float dt, bool snap);
  void go(const Stage& st, Herd& h, Vector3 rider);
  void stepHerd(const Stage& st, Herd& h, Vector3 rider, float speed, float dt);
  void stepBeast(const Stage& st, Herd& h, Beast& b, Vector3 rider, float dt);
};

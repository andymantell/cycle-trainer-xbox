// Streams that flow (Andy, 2026-12-23: water piling up behind rocks, and a
// wake when you ford it; docs: the write-up's idea 6). The water of every
// channel (Terrain::addChannel) near the rider, worked out rather than
// painted: the shallow water equations on a grid of 10 cm squares over the
// stream's own bed, with the stones that stand in it. So it backs up behind
// a boulder and slides round it, runs shallow and fast over a bar, lies
// slack in the pools, and slops about when a wheel goes through.
//
// The grid is a square window round the rider (kSpan across), moved on as
// they ride. Only the squares in a channel are worked out: a stream two or
// three metres wide is some 10,000 of them. All of it is on the CPU, on a
// thread of its own (StreamWater), a frame behind the rider.
//
// How it stays the stream the land was cut for: the land's channels have a
// level all along them (Terrain::Channel::pts), and its drawn water lies at
// that level further off. So each channel carries one steady flow (m3/s),
// chosen from its slope as a real stream of its size would, and the bed's
// drag at each place is what holds that flow at the channel's level there.
// The stones do the rest. In the last metres before the window's edge, and
// at a channel's ends, the water is eased to the channel's level and flow,
// which feeds it at the top, drains it at the bottom, and joins it to the
// drawn water outside.
//
// The wide rivers (landform.h River) are worked out the same way by a second
// one of these, on squares two and a half times the size: a river lies some 20 m off the
// trail, and is seen for 30 m and more along it.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "rl.h"

struct Stage;
class Terrain;

// Streams worked out, and the stones for them to break on; false: painted
// ripples on the channels' own level, as before (--streams old).
extern bool gStreams;
extern bool gRiverCalm;  // FILM ONLY, to go before merging: --rivers waves, without kCalm

// One corner of the water's surface, laid out as the renderer's own
// vertices are (renderer.cpp kWorldLayout, 36 bytes).
struct StreamVertex {
  float pos[3];
  unsigned char col[4];  // the water's colour
  float nrm[3];          // x, z: how the surface tilts (rise per metre); y: kStreamMark + the foam (0..1)
  unsigned char mat[4];
  uint16_t uv[2];        // the current (m/s, x and z), as halves
};
static_assert(sizeof(StreamVertex) == 36, "the renderer's vertex");
// A normal's y from here up says "a stream worked out" to water_ps.
constexpr float kStreamMark = 2.0f;

// The surface as last worked out, for the renderer: owned by StreamWater.
struct StreamSurface {
  std::vector<StreamVertex> verts;
  std::vector<uint32_t> index;
  // Where it stands in for the land's own drawn streams: the square of
  // this half size round (x, z). 0: nowhere.
  float x = 0, z = 0, half = 0;
};

// Something pushing the water: a wheel.
struct StreamPush {
  Vector3 p{};     // where it touches the ground
  Vector3 v{};     // how it moves (m/s)
  float r = 0.1f;  // how wide a patch it shoves
};

class StreamSim {
 public:
  static constexpr int kN = 384;
  static constexpr float kDx = 0.1f;
  static constexpr float kSpan = kN * kDx;   // 38.4 m
  static constexpr float kEase = 1.6f;       // the band inside the edge eased to the channel's own flow
  static constexpr float kStep = 0.0112f;    // seconds a step: three to a frame at 30 fps (the stability limit, with room, is about 0.018)
  static constexpr float kRiverDx = 0.25f;   // a river's squares; two steps to a frame
  static constexpr float kDry = 0.004f;      // less water than this is none
  // How long a river's drawn level takes to follow the one worked out, seconds.
  // New water starts at the channel's level and finds its own, some
  // centimetres off, by sending waves up and down the whole river: at the
  // start, and each time the window moves on. (Andy, 2026-12-25: "weird
  // ripples".) What the stones hold up stands still, and still shows.
  static constexpr float kCalm = 2.5f;

  // rivers: the rivers' channels, on their own squares; else all the others.
  explicit StreamSim(bool rivers = false) : rivers_(rivers), dx_(rivers ? kRiverDx : kDx), step_(rivers ? 0.0168f : kStep) {}
  float span() const { return span_; }                       // the window's side, metres
  float reach() const { return span_ / 2 - inset_ - (rivers_ ? 6.0f : 2.8f); }  // how far out from its focus it is drawn
  bool mine(const Terrain& t) const;                         // whether the stage has any channel of its sort

  // The window over `focus`, moved if it has got more than a few metres
  // from its middle: what it still covers is kept, the rest starts at the
  // channel's own level and flow. True if there's any stream in it.
  bool follow(const Stage& st, Vector3 focus);
  void drawAsIs() { s_ = e_; }  // (it has had its time: settled)
  void clear() { stage_ = nullptr, wet_ = 0; }
  // On by dt seconds, in equal steps of kStep or a little under.
  void run(float dt, const StreamPush* push = nullptr, int pushes = 0);
  // The surface as it is now. half: how far out from (x, z) it is to be
  // drawn (kept inside the window's eased edge).
  void surface(StreamSurface& out, float x, float z, float half) const;

  int wetCells() const { return wet_; }     // squares in a channel (whether or not there's water in them now)
  bool any() const { return wet_ > 0; }
  const Stage* of() const { return stage_; }  // the stage it's on
  // For the tests and tools: the water's level, depth and current at (x, z).
  // False where there's no channel in the window.
  struct At {
    float level, depth, u, w, foam, design, bed;
  };
  bool at(float x, float z, At* out) const;
  float minX() const { return x0_; }
  float minZ() const { return z0_; }

 private:
  bool rivers_;
  float dx_, step_, span_ = float(kN) * dx_, ease_ = kEase * dx_ / kDx;
  float inset_ = rivers_ ? 12.0f : 0.0f;  // the window's outer metres, left alone (rivers: 72 m of one is enough)
  struct Flow {  // a channel, once looked at
    bool known = false;
    float q = 0;                  // what it carries, m3/s
    std::vector<float> v, drag;   // at each of its points: the mean speed, and the drag that holds it there
  };
  struct Span {
    int z, a, b;  // cells [a, b) of row z
  };
  const Stage* stage_ = nullptr;
  int stageIndex_ = -1;
  std::vector<Flow> flows_;
  float x0_ = 0, z0_ = 0;  // the window's corner
  int wet_ = 0;
  struct Cell {
    uint16_t x, z;
  };
  std::vector<Span> rows_;
  std::vector<int> eased_;  // the squares eased to the channel's own
  std::vector<Cell> near_;  // those in a channel or beside one: where the surface can be
  // By cell: 1 in a channel; the bed (stones and all); the water's level;
  // its depth; the foam; the channel's own level, flow and drag; how
  // strongly it's eased to them.
  std::vector<uint8_t> in_;
  std::vector<float> b_, e_, h_, f_, de_, du_, dw_, cd_, ez_;
  std::vector<float> off_;  // how far off the channel's own level its water starts and is held at the edges: as the water beside it had settled (a river's)
  std::vector<float> even_;  // the channel's own level, without its kinks on a bend (a river's)
  std::vector<float> s_;  // the level drawn, a river's (kCalm)
  std::vector<Color> tint_;
  // By face (the -x and -z sides of the cell): the speed through it, and the flow.
  std::vector<float> u_, w_, qu_, qw_, u2_, w2_, f2_;
  std::vector<float> ou_, ow_;  // 1 where there's channel on both sides of it, else 0

  void learn(const Stage& st, size_t channel);
  void fill(const Stage& st, const std::vector<uint8_t>& kept);
  void settleNew(const std::vector<uint8_t>& kept, const std::vector<uint8_t>& held);
  void step(float dt, const StreamPush* push, int pushes);
};

// The sim on a thread of its own: each frame takes what the last run made
// and sets the next one going, if that's done; no frame waits for it.
class StreamWater {
 public:
  explicit StreamWater(bool rivers = false) : sim_(rivers) {}
  ~StreamWater() { stop(); }
  // Each frame: where the rider is, the wheels, and the time gone by.
  // `ahead`: where the window should be centred (a little up the way).
  void update(const Stage& st, Vector3 ahead, const StreamPush* push, int pushes, float dt);
  // As if the rider had been there a while (shots, a jump): here and now.
  void settle(const Stage& st, Vector3 ahead, float seconds = 6);
  void clear();  // a new stage: nothing of the old one is used after this returns
  // The surface to draw this frame (stays put until the next update).
  const StreamSurface& surface() const { return shown_; }
  float runMs() const { return ms_; }  // what the last run took, on its thread
  // How many of the frames since this was last asked had new water to draw, 0..1.
  float freshShare() {
    const float f = asked_ ? float(drew_) / float(asked_) : 0.0f;
    asked_ = drew_ = 0;
    return f;
  }

 private:
  // Seconds in one run, a frame's at 30 fps: the time a late run lost is let
  // go. (Made up in the next, that one took twice as long, so was late too,
  // and so on for good: new water every other frame.)
  static constexpr float kMostAtOnce = 0.0336f;
  StreamSim sim_;
  StreamSurface shown_, made_;
  std::thread thread_;
  std::mutex m_;
  std::condition_variable cv_;
  bool busy_ = false, quit_ = false, fresh_ = false;
  const Stage* st_ = nullptr;
  Vector3 at_{};
  std::vector<StreamPush> push_;
  int asked_ = 0, drew_ = 0;
  float dt_ = 0, owed_ = 0;  // what the run going on is of; and the time gone by since that was set going
  std::atomic<float> ms_{0};
  void work();
  void wait();
  bool working();
  void stop();
};

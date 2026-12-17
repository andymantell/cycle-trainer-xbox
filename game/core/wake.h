// The rider's mark on the world (Andy, 2026-12-07: "a world that reacts"):
//
//  - The wake: where the bike is and where it has just been, a line of
//    points the shaders push the grass and the plants away from (world.hlsli
//    wakePush). Brushed aside as the bars and legs go by, the blades spring
//    back up over a second or two behind.
//  - Tyre tracks: on a mountain bike's trail, the print of the tyres pressed
//    into the soil behind the wheels, deepest in the mud, faint on dry hard
//    pack, a groove in sand and snow. Laid as the bike rolls (not drawn
//    ahead of it), lying on the trail's own surface (trailSurface), kept for
//    the last few hundred metres.
//
// Both follow the ridden line (the road's centre plus Rider::trailOffset),
// which is where the bike's wheels are (Rider::pose).
#pragma once
#include <deque>

#include "rl.h"
#include "meshes.h"
#include "scene.h"

struct Stage;
class SceneSink;

// How much of a print the ground takes, by what it is (0: none).
struct TrackGround {
  float depth = 0;  // 0..1: how dark and how wide the print is
  Color tint{};     // the print's colour (the bottom of the groove)
};
// What the trail at course distance s takes: none on a road, a bridge, an
// obstacle or in a ford's water; otherwise by the biome and the trail's mud
// (Terrain::mudAt, core/mud.h).
TrackGround trackGround(const Stage& st, float s);

class RiderWake {
 public:
  // Each frame, where the bike's front and rear wheels touch the ground
  // and the clock. A jump (more than a few metres from the last) starts it
  // afresh.
  void follow(Vector3 front, Vector3 rear, float clock);
  void clear() { n_ = 0, haveBike_ = false; }
  // As if the bike had just ridden up to s along the stage's line at `speed`
  // (for the probe and the shots, which stand the rider still).
  void prime(const Stage& st, float s, float speed, float clock, float wheelFront, float wheelRear);
  // Into the frame's constants (FrameView::wake): the bike, then the line
  // behind it, each point's strength (w) by how long ago it was ridden.
  void put(FrameView& f, float clock) const;

  // How far apart the line's points are (metres), and how long a brushed
  // blade takes to stand up again (seconds, to a third).
  static constexpr float kSpacing = 0.5f, kRecover = 1.1f;

 private:
  static constexpr int kHistory = kWakePoints - 2;
  struct Point {
    Vector3 p;
    float t;
  };
  Point hist_[kHistory]{};  // newest first
  int n_ = 0;
  Vector3 front_{}, rear_{};
  bool haveBike_ = false;
};

class TyreTracks {
 public:
  ~TyreTracks() { clear(); }
  // The bike's front wheel is at course distance `front`; anything between
  // the last call and this is pressed into the trail (from `rear` on:
  // the rear wheel follows the front's print). A jump starts a new track.
  void follow(const Stage& st, float front);
  // As if just ridden from s0 up to s (the probe and the shots).
  void prime(const Stage& st, float s0, float s);
  void clear();  // (and frees the meshes): a new stage, a new ride
  // The prints within reach of the camera (detail up close, a plain
  // groove further off). Scene pass only.
  // viewProj: the camera's (raymath's), to leave out what's behind it.
  void draw(SceneSink& out, Vector3 eye, const Matrix& viewProj) const;

  long triangles() const;  // in the meshes kept now (tests)
  int chunks() const { return int(chunks_.size()); }
  int overflows() const { return overflows_; }  // stretches that didn't fit their chunk's room (tests: none)
  // The prints' surface at course distance s: the trail's top under the
  // wheels, as trailSurface lays it (tests: they lie on it).
  static float trailTopAt(const Stage& st, float s);

  // A chunk of track (metres), how far apart its samples are, and how much
  // is kept behind the rider.
  static constexpr float kChunk = 4.0f, kStep = 0.125f, kKeep = 400.0f;
  // Tread up close; past this the plain groove only.
  static constexpr float kDetail = 14.0f;

 private:
  // Each chunk's meshes grow where they are on the GPU (ReserveMesh): as
  // the bike rolls on only the new stretch's triangles are made and sent
  // (the whole open chunk went up again every quarter metre, into a new
  // buffer each time: 10-12 ms of the frame and the 40-50 ms stalls in the
  // 422b9d7 tour, the buffers waiting behind the next stage's building).
  struct Chunk {
    float s0 = 0, s1 = 0;
    // The groove and the knobs' prints up close; the groove alone, a shade
    // darker, further off. (Not near/far: macros on Windows.)
    Mesh groove{}, tread{}, plain{};
    Vector3 mid{};
    BoundingBox box{{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}};  // the samples so far
    BoundingBox drawBox{};  // (and a little round them)
    bool sealed = false;
    float grooveTo = 0, treadTo = 0;  // how far each part reaches
    Vector3 midSum{};
    int mids = 0;
  };
  // Room for a chunk's vertices: the groove's strips (two triangles each
  // kStep) and the tread's rows (at most three knobs each kPitch), with
  // a little over for where a call ends between samples.
  static constexpr float kPitch = 0.032f;
  static constexpr int kGrooveRoom = (int(kChunk / kStep) + 4) * 6;
  static constexpr int kTreadRoom = (int(kChunk / kPitch) + 4) * 3 * 6;
  static void freeChunk(Chunk& c);
  std::deque<Chunk> chunks_;
  float laid_ = -1e9f;  // the print reaches this far
  mutable int overflows_ = 0;
  void build(const Stage& st, Chunk& c) const;
  void lay(const Stage& st, float upTo);
};

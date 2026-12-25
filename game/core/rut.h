// Ruts: soft ground that the wheels really press down (snow on Lapland's
// trail). Not a picture of a track: round the
// rider the trail is a finely divided surface standing a hand's thickness
// of loose snow over the trail's ribbon, and the front
// wheel leaves a true channel in it, its floor where the tyre runs, its
// walls the tyre's own shape at the front, and what was pushed aside heaped
// along both edges.
//
// How: the bike always rides the trail's own line (Road::at), so what the
// rut will look like at each point is known before the wheel gets there.
// The surface is made in short lengths (kChunk) ahead of the rider, each
// with both shapes, as it lies fresh and as the wheel leaves it, and the
// vertex shader takes each vertex from the one to the other as the front
// wheel comes to it (world.hlsli rutPressed: all it needs is how far along
// the length the wheel is). Nothing is written to the GPU as the wheel
// turns. There is no map of the ground from above and no record of marks
// kept: the ridden stretch is one distance along the trail.
//
// Past kReach the surface dissolves into the plain ribbon under it, with
// the flat print TyreTracks lays (wake.h), which up close lies on the
// rut's floor as its tread.
//
// Snow only (Andy, 2026-12-23): in mud the ribbon's own rut (scenery.cpp
// trailSurface) already looked much the same.
#pragma once
#include <cstdint>
#include <vector>

#include "meshes.h"
#include "rl.h"
#include "terrain.h"

struct Stage;
class SceneSink;

// Off: flat prints on the trail, as before (--ruts on|off). Read as the ride goes.
extern bool gRuts;

// The ground's give at course distance s.
struct RutGround {
  float amount = 0;  // 0 none (firm, a bridge, an obstacle, tarmac) .. 1
  float depth = 0;   // how far the wheel sinks in, metres
  float floor = 0;   // world y of the rut's floor on the riding line, where the tyre runs
  float bed = -1e9f; // the floor as the surface is drawn there (easing into the land by amount); -1e9: none
};
RutGround rutGround(const Stage& st, float s);
// The low lip the groomer's drag leaves along each side of a snow trail
// (scenery.cpp trailSurface, and over it here): as a berm's share, 0.02..0.2,
// half of it metres high. f: the road point's index (s + Road::lead).
float groomedLip(float f, bool right);
// The same at s metres along, and none on or beside a village's lane.
float groomedLip(const Terrain& t, float s, float lead, bool right);

// The surface's height over the rut's floor at `off` metres right of the
// riding line, s along: fresh, or once the wheel has been. (For the mesh,
// tests and tools; full amount, before it eases into the land.)
float rutFresh(const RutGround& g, float off, float s);
float rutPressed(const RutGround& g, float off, float s);

class RutTrail {
 public:
  ~RutTrail() { clear(); }
  // The front wheel is at course distance `front`: makes a little more of
  // the surface ahead (all: everything in reach at once, for a shot).
  void follow(const Stage& st, float front, bool all = false);
  // The ridden stretch starts here (a ride's start, a jump).
  void startAt(float s) { from_ = s; }
  void clear();
  // Scene pass only.
  void draw(SceneSink& out, Vector3 eye, const Matrix& viewProj) const;

  long triangles() const;  // in the lengths kept now
  int chunks() const;      // of them, those with any soft ground
  // What the shader is given for a length starting at s0 with the wheel at
  // front (world.hlsli morphed, PoseMix::wheel): bit 30, and in
  // the low 20 how far into it the wheel is, 4096 to a metre from -128.
  static uint32_t wheelCode(float s0, float front);
  // The shader's twin: how far pressed (0..1) a vertex `along` metres into
  // the length is.
  static float pressed(float along, uint32_t code);

  static constexpr float kChunk = 4.0f, kStep = 0.05f;  // a length, and its rows
  static constexpr int kRows = 81;                      // (kChunk / kStep + 1)
  static constexpr float kReach = 34.0f;                // drawn this far from the camera
  // The bike stood some 5 cm clear of the trail's ribbon (Rider::pose): on
  // soft ground it settles this much lower, so the ground needn't stand up
  // to meet it (Rider::sink, by amount).
  static constexpr float kSettle = 0.035f;
  // How far ahead of the axle the tyre meets the surface: its circle's
  // chord at a full rut's depth, squared (2 x radius x depth).
  static constexpr float kNose2 = 2 * 0.372f * 0.055f;
  static const std::vector<float>& columns();  // the vertices across: offsets, metres

 private:
  struct Row {
    std::vector<Vector3> p, q;  // fresh, pressed
    std::vector<float> ao;      // how shut in the pressed one is (0..1)
    float s;
    bool soft;
  };
  struct Chunk {
    int k;  // its place along the road: s0 = k * kChunk
    std::vector<Row> rows;
    // Its vertices, one per point, as it lies and pressed, made from the
    // rows a few at a time too (`shaped` of them so far), under the land's
    // own look every half metre along and at a few offsets across.
    Soup lie, press;
    int shaped = 0;
    static constexpr int kLooks = 9, kAcross = 5;
    std::vector<Terrain::LandLook> look;
    bool done = false;
    Mesh set{};
    int triangles = 0;
    BoundingBox box{};
  };
  void addRow(const Stage& st, Chunk& c) const;
  bool begin(const Stage& st, Chunk& c) const;  // the vertices' room, the land's look (false: nothing soft in it)
  void shapeRow(const Stage& st, Chunk& c) const;
  void send(Chunk& c) const;
  std::vector<Chunk> chunks_;
  float from_ = -1e9f, front_ = -1e9f;
};

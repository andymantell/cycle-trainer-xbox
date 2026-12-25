// The land's surface kept from frame to frame: drawn once from straight
// above into square maps round the camera, and read back by the lit pass
// rather than worked out again for every pixel (d3d12/ground_cache.hlsli
// has how it is laid out). This is which strips of which maps want drawing.
#pragma once
#include <vector>

// --ground-cache off: the land worked out per pixel, as before.
extern bool gGroundCache;
// For stills: all that is wanted at once, not a frame's share at a time.
extern bool gGroundWhole;
// The GPU probe only: draws the strips a ride at this speed (m/s) at 30
// frames a second would, though the camera stands still. 0: none.
extern float gGroundRide;

constexpr int kGroundRings = 8, kGroundTexels = 1536;  // (ground_cache.hlsli)
constexpr float kGroundFinest = 0.0035f;               // the first map's texel, metres; each next one's is kGroundStep times it
constexpr float kGroundStep = 1.7f;
// How far ahead of the camera, along its view, a map is centred, of half its
// width: what lies behind it needn't be held, so what lies ahead can be in a
// finer map. (In a map a pixel's worth of ground spans at least a texel or so.)
constexpr float kGroundAhead = 0.75f;
constexpr int kGroundSnap = 16;                        // texels a map moves by, and
constexpr int kGroundStir = 2;                         // not until it is this many of those out (a camera that nods would draw the same strip over and over)
constexpr long kGroundShare = 800000;                  // texels drawn a frame at most
// The woodland floor follows the canopy map, which is whole only this far
// round the rider: the maps that show it stop there, those beyond have none.
constexpr float kGroundFloorReach = 34.0f;

class GroundPlan {
 public:
  // Texels of a map, x and z, counted from the world's origin (the first in, the last out).
  struct Rect {
    int x0 = 0, z0 = 0, x1 = 0, z1 = 0;
    bool empty() const { return x1 <= x0 || z1 <= z0; }
    long area() const { return empty() ? 0 : long(x1 - x0) * long(z1 - z0); }
  };
  struct Piece {
    int ring;
    Rect at;
  };
  static float texel(int ring) {
    float t = kGroundFinest;
    for (int k = 0; k < ring; k++) t *= kGroundStep;
    return t;
  }
  // Whether a map shows the woodland floor (the one inside it stops short of kGroundFloorReach).
  static bool hasFloor(int ring) { return ring == 0 || texel(ring - 1) * kGroundTexels * 0.5f < kGroundFloorReach; }
  // How far off a map is looked at from, about.
  static float distance(int ring) { return texel(ring) * kGroundTexels * 0.5f * 1.3f; }

  void forget(bool floorOnly = false) {
    for (int k = 0; k < kGroundRings; k++)
      if (!floorOnly || hasFloor(k)) held_[k] = Rect{};
  }
  // The strips to draw this frame, with the camera over (x, z) looking along
  // (lookX, lookZ), any length (none: straight down): no more than
  // `share` texels of them, the coarsest map's first (whatever a finer one
  // hasn't got yet is read from it). Each map holds one whole rectangle at
  // all times: held(), these strips drawn. floor: the stage has a woodland floor.
  const std::vector<Piece>& plan(float x, float z, float lookX, float lookZ, bool floor, long share);
  const Rect& held(int ring) const { return held_[ring]; }
  // Lets go of the strips a move of (dx, dz) metres would want drawn anew (gGroundRide).
  void wear(float dx, float dz);

 private:
  Rect held_[kGroundRings];
  int centre_[kGroundRings][2] = {};
  float worn_[kGroundRings][2] = {};
  std::vector<Piece> pieces_;
};

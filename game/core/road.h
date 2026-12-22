// The road's path through the world, laid out from the course by a turtle
// that drives it a metre at a time. Over open ground it's laid as a real
// road or trail is: straights joined by bends of every kind (kinks,
// sweepers, tight turns, S-bends), eased in and out, wandering either side
// of a slowly bending axis; gently through gorges, villages and beside
// rivers, straight over bridges and a trail's built features. Where the
// course climbs steeply for a long way it folds into a stack of hairpins
// (lacets), each leg its own length and angle, each bend its own radius.
// The road runs on past both ends of the course to the edges of the
// stage's block of land.
#pragma once
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "course.h"
#include "rl.h"

struct RoadPoint {
  Vector3 pos;      // centre line, on the road surface
  Vector3 forward;  // unit tangent, horizontal
  Vector3 right;    // unit, horizontal, to the rider's right
  float hairpin;    // 0 on open road, 1 in a hairpin
  int outside;      // which side (+1 right, -1 left) is a hairpin's outside
  bool played = false;  // a hairpin folded in for the fun of it, not by the climb (road.cpp foldForPlay)
};

struct Road {
  std::vector<RoadPoint> pts;  // one per metre, from -lead to course length + tail
  float width = 6;
  float lead = 0, tail = 0;

  // The riding line's sharper shapes (a drop's lip, the rocks of a rock
  // garden), too fine for a point a metre: how far over the line above the
  // wheels run, `step` metres apart from course distance `from`. In order,
  // none overlapping; at() adds them. (liftRoad fills them in, once the
  // land and scenery are built.)
  struct Over {
    float from = 0, step = 0.1f;
    std::vector<float> y;
  };
  std::vector<Over> over;

  // The easier ways round some of a trail's obstacles (line_choice.h): the
  // way's offset to the right of the centre line and its height, `step`
  // apart from course distance `from`. at() follows one that is taken.
  struct Way {
    static constexpr float step = 0.5f;
    float from = 0, to = 0;
    int side = 0;       // +1 right, -1 left
    int obstacle = -1;  // which of the course's
    std::vector<float> off, y;
    bool taken = false;
  };
  std::vector<Way> ways;
  const Way* wayAt(float s, bool takenOnly) const;
  // An invented place's other trails near this one (place.h), a point every
  // couple of metres, in runs; and which of their stretches lie in each 8 m
  // square, to find the nearest quickly.
  std::vector<std::vector<Vector3>> paths;
  std::unordered_map<int64_t, std::vector<std::pair<int, int>>> pathsNear;
  void addPath(std::vector<Vector3> p);
  float wayDist(float x, float z) const;  // level distance to the nearest way round or other trail (1e9: none near)

  RoadPoint at(float s) const;  // s = course distance; negative is the run-in
  float first() const { return -lead; }
  // Exact horizontal distance (metres) from (x, z) to the centre line,
  // searched within `window` metres of course distance sHint. (Terrain's
  // roadDistAt is a grid's guess, up to a cell's half off near the line:
  // fine for shaping land, not for where a wall must stop.)
  float distTo(float x, float z, float sHint, float window = 15) const;
  float last() const { return float(pts.size() - 1) - lead; }
};

Road buildRoad(const Course& c, float lead = 110, float tail = 110);

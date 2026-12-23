// Where a cat could get up beside the trail and sit: the flat tops of the
// boulders, stumps, fallen logs and dry-stone walls that stand there, each
// with a clear jump up to it and down again. Found from the models' own
// triangles as the scenery is built (companion.h uses them).
#pragma once
#include <string>
#include <vector>

#include "rl.h"

struct Course;
struct Road;
class Terrain;
struct Detail;

struct Perch {
  // By the trail: course distance, and metres to the right of the line.
  struct Spot {
    float s, off;
  };
  Vector3 p;     // where it sits
  Spot at;       // the same, by the trail
  Spot up;       // the ground it springs from
  Spot down;     // and the ground it lands on, going on along the trail
  float height;  // over the land under it, m
};

// A model lying on its own (not one of the instanced layers).
struct LyingThing {
  std::string part;
  Matrix m;
};
// Whether a model is something to climb: a rock, a log, a stump, a bale, a wall's stone.
bool climbable(const std::string& part);

// In order along the trail, no two of a side within a few metres. Call it
// before `detail` is packed (Detail::finish).
std::vector<Perch> findPerches(const Course& c, const Road& road, const Terrain& t, const Detail& detail, const std::vector<LyingThing>& lying,
                               const std::vector<Vector2>& trunks);

// A jump from `from` to `to`, as a body flies: just clearing the higher of
// the two. Its time in the air, and where it is `time` seconds into it.
float leapTime(Vector3 from, Vector3 to);
Vector3 leapAt(Vector3 from, Vector3 to, float time, Vector3* velocity = nullptr);

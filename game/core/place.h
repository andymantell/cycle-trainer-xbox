// A real place (game/places/<id>/, built by tools/places/build_place.py):
// the land's heights from survey data (Environment Agency lidar where
// there is any, OS Terrain 50 beyond it) and a real trail through it, with
// what the trail passes and the map's features round it (OpenStreetMap).
//
// A named route (route.h) whose file says "place" rides that trail: each
// stage is a stretch of it ("from"/"to", metres along it), and the stage's
// road, land and skirt come from the place instead of the seed.
//
// The place's frame: x metres east of its origin, z metres south (the
// game's frame: riding east, +z is to the right), y metres above sea level.
// No GL: safe anywhere.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "rl.h"

struct HeightGrid {
  float x0 = 0, z0 = 0, cell = 1;  // the first sample's x and z (its north-west corner)
  int nx = 0, nz = 0;
  std::vector<float> h;            // row by row, north to south
  bool covers(float x, float z, float margin = 0) const;
  float at(float x, float z) const;  // bilinear; clamped at the edges
};

struct RealPlace {
  std::string id, name;
  std::string credit;  // who the data is from: shown with the route
  HeightGrid nearLand, farLand;
  float dataCell = 50;  // the near land's survey spacing (2 m lidar; 50 m where only Terrain 50 reached)
  // The trail: a point every metre (x, z), and the land's height under it,
  // smoothed along it a little (the survey's metre-scale bumps aren't the
  // riding line).
  std::vector<Vector2> trail;
  std::vector<float> trailY;
  // What the trail passes: named tors, bridges, hamlets, at metres along it.
  struct Pass {
    float at = 0, off = 0;
    std::string name, kind;
  };
  std::vector<Pass> passes;
  // Map features (place frame).
  struct Area {
    std::string kind;  // wood, scrub, heath, grass, farmland, water, rock
    std::vector<Vector2> ring;
  };
  struct Line {
    std::string kind;  // stream, river, hedge, wall
    std::vector<Vector2> pts;
  };
  struct Spot {
    Vector2 p{};
    std::string name, kind;  // a tor, rock or stone
  };
  std::vector<Area> areas;
  std::vector<Line> lines;
  std::vector<Spot> tors;

  // How wooded (0..1) the map says it is, every 4 m over the near land: its
  // woods 1, scrub 0.4, softened over about 8 m at their edges.
  HeightGrid cover;
  float woods(float x, float z) const { return cover.covers(x, z) ? cover.at(x, z) : 0.0f; }

  float length() const { return trail.empty() ? 0 : float(trail.size() - 1); }
  // The land's height at (x, z): the near grid where it reaches (blended
  // into the far one over its last 100 m), the far grid beyond.
  float height(float x, float z) const;
  // The trail at s metres along it; before its start or past its end it
  // carries straight on.
  Vector2 trailAt(float s) const;
  float trailHeight(float s) const;
};

// Loads game/places/<id>/ (once; later calls share it). Throws
// std::runtime_error naming what's wrong.
std::shared_ptr<const RealPlace> loadPlace(const std::string& id);
std::shared_ptr<const RealPlace> loadPlaceFrom(const std::string& dir);

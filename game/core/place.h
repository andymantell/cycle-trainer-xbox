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
//
// Or an invented one (tools/places/export_invented.py): a map drawn for the
// game, with several trails between its junctions, what grows where a class
// to each sample, and the sea at a level of its own. Each stage of a route
// through it rides one of the trails.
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

// A place's land and what lies on it, sample by sample: the same whichever of
// its trails is ridden, so all of them share one (over 100 MB otherwise, held
// all session: Skimdalen has a dozen trails).
struct PlaceLand {
  HeightGrid nearLand, farLand;
  // How wooded (0..1) the map says it is, every 4 m over the near land: its
  // woods 1, scrub 0.4, softened over about 8 m at their edges.
  HeightGrid cover;
  // An invented place's: how much of the wood there is spruce (0: birch), and
  // whether it's bog, lake or river (nothing grows a trunk there).
  HeightGrid spruce, wet;
  // A surveyed place's open heath (0..1): bracken and turf, by the map.
  HeightGrid heath;
  // Its lakes: how far a point is into one (0 on land, 0.5 at the shore, 1
  // out in it).
  HeightGrid lake;
  // The land's height at (x, z): the near grid where it reaches (blended
  // into the far one over its last 100 m), the far grid beyond.
  float height(float x, float z) const;
};

struct RealPlace {
  std::string id, name;
  std::string credit;      // who the data is from, in full
  std::string creditLine;  // the same in a line: shown with the route
  std::shared_ptr<const PlaceLand> land;  // (shared by the place's trails)
  bool invented = false;
  float sea = -1e9f;   // the sea's level, where the map reaches it
  float dataCell = 50;  // the near land's survey spacing (2 m lidar; 50 m where only Terrain 50 reached)
  // The trail: a point every metre (x, z), and the land's height under it,
  // smoothed along it a little (the survey's metre-scale bumps aren't the
  // riding line).
  std::vector<Vector2> trail;
  std::vector<float> trailY;
  // Where a stage on it begins and ends (an invented place's trail carries on
  // past both, along the ones it meets).
  float start = 0, end = 0;
  // The place's other trails, where they part from this one and beside it.
  std::vector<std::vector<Vector2>> others;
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
    std::string kind;  // stream, river, hedge, wall, bank (a hedge bank), lane, track, path; fall: a river's waterfall, its lip to its foot
    std::vector<Vector2> pts;
    float half = 0;  // half its width, where the map says
    std::string surface;  // a lane's or track's: asphalt, compacted, ground...
  };
  // The trail's bridges over the river: metres along it, end to end.
  struct Span {
    float from = 0, to = 0;
  };
  std::vector<Span> spans;
  // A surveyed place's buildings, block by block: a w by d oblong about p,
  // turned by yaw as a model is, its front to its own +z.
  struct Building {
    Vector2 p{};
    float w = 0, d = 0, yaw = 0;
    std::string style;  // a house's model ("cottage"), or one of mapped.h's
  };
  std::vector<Building> buildings;
  // What people have built in an invented place.
  struct Thing {
    std::string model;
    Vector2 p{};
    float yaw = 0, scale = 1;
  };
  std::vector<Thing> things;
  struct Spot {
    Vector2 p{};
    std::string name, kind;  // a tor, rock or stone
  };
  std::vector<Area> areas;
  std::vector<Line> lines;
  std::vector<Spot> tors;

  // The level its lakes' water stands at.
  float lakeY = -1e9f;
  float lakeAt(float x, float z) const { return land->lake.covers(x, z) ? land->lake.at(x, z) : 0.0f; }
  float woods(float x, float z) const { return land->cover.covers(x, z) ? land->cover.at(x, z) : 0.0f; }

  float length() const { return trail.empty() ? 0 : float(trail.size() - 1); }
  float height(float x, float z) const { return land->height(x, z); }
  // The trail at s metres along it; before its start or past its end it
  // carries straight on.
  Vector2 trailAt(float s) const;
  float trailHeight(float s) const;
};

// Loads game/places/<id>/ (once; later calls share it). Throws
// std::runtime_error naming what's wrong.
// trail: which of an invented place's trails (its first if empty).
std::shared_ptr<const RealPlace> loadPlace(const std::string& id, const std::string& trail = "");
std::shared_ptr<const RealPlace> loadPlaceFrom(const std::string& dir, const std::string& trail = "");

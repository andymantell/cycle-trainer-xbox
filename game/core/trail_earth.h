// A trail's earthworks: the ground itself shaped by a builder's spade (or
// by years of tyres): berms banked up round the outside of its bends, and
// the obstacles that are humps of earth (obstacle.h obstacleIsEarth:
// rollers, whoops, tabletops, the platforms of drops and rock steps), or of
// the bedrock coming through it (a slab).
//
// The land's grid is metres across, far too coarse for these, so each is a
// height over it, worked out exactly at any point: the land's own height
// for whatever stands on it (Terrain::surfaceAt adds it, so grass, leaves
// and stones lie on a berm, not buried in it), a fine patch of mesh over
// it (scenery.cpp putEarth), and the riding line (liftRoad for the
// obstacles; TrailEarth::lift for the berms).
//
// Plain maths: no GL, safe on a worker thread.
#pragma once
#include <cstdint>
#include <vector>

#include "course.h"
#include "landform.h"
#include "road.h"

struct EarthWork {
  bool berm = false;
  float from = 0, to = 0;  // course distance: a berm's ends (nothing there), an obstacle's
  int side = 1;            // a berm's: which side of the trail its bank is (+1 right)
  float height = 0;        // a berm's crest over the land at its highest, metres
  Obstacle o;              // else the obstacle
  uint32_t seed = 0;
  // How far it spreads left and right of the centre line.
  float reachL = 0, reachR = 0;
};

// A berm's cross-section: a bowl from kBermIn inside the centre line,
// steepening to its crest kBermCrest out, then its back.
constexpr float kBermIn = 0.9f, kBermCrest = 1.45f;

class TrailEarth {
 public:
  std::vector<EarthWork> works;  // in order along the trail

  // Its height over the land x metres along work w (0 at its start), off
  // metres to the right of the trail's centre line. Never less than 0.
  static float heightOf(const EarthWork& w, float x, float off);
  // Over the land at a point of the world (0 away from them all).
  float at(const Road& road, float x, float z) const;
  // The berms' share of the riding line's height at course distance s.
  float lift(float s) const;
};

// The riding line's height of an earth obstacle x metres in, smooth
// (rollers' are given a metre apart).
float earthLift(const Obstacle& o, float x);

// Where they go: the course's obstacles (placed already), and a berm round
// every bend sharp enough to want one, higher the tighter and longer it is
// and as far as the biome's trails are built or just worn. None on a real
// place's trail, a groomed snow trail, or by a bridge, a ford or a village.
TrailEarth planEarth(const Course& c, const Road& road, const Landform& form);
// How built a biome's berms are: 1 a bike park's, 0 none.
float bermScale(BiomeId b);

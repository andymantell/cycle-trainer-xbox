// Things to ride up and over on a mountain bike trail: a web of roots, a
// pile of logs, a slab of rock to roll over, a timber ramp, a pair of dirt
// rollers. Each one is a short, sharp effort: the trail rides steeper for a
// few seconds as the rider reaches it (so in hills mode the trainer pushes
// back, and the rider on screen slows unless they push too), then a little
// easier as they roll off the far side. The rider and the cameras are
// lifted over it along the line its model is built to.
//
// Obstacles ask for that effort only where the ride has no target power to
// hold (free riding: climbs, rolling hills, random rides). They go on
// trail away from switchbacks, bridges, villages, gantries and the summit,
// the rigid ones where it's straight. Riders under 14
// get the gentle level at most: the same things to ride over, half the push.
//
// Plain maths: no GL, safe on a worker thread.
#pragma once
#include <vector>

#include "course.h"
#include "landform.h"
#include "road.h"

constexpr int kObstacleKinds = 12;
enum ObstacleLevel { kObstaclesOff = 0, kObstaclesGentle = 1, kObstaclesFull = 2 };

const char* obstacleName(ObstacleKind k);   // "Log pile"
// The model laid on the trail (along X from its start), or "" for the
// rollers, which are heaped up out of the trail's own dirt in scenery.cpp.
const char* obstacleModel(ObstacleKind k);
float obstacleLength(ObstacleKind k);       // whole metres
float obstacleHeight(ObstacleKind k);       // the top of its riding line, m
// The extra grade at the full level, percent.
float obstacleBump(ObstacleKind k);
// How high the riding line is `x` metres into an obstacle: straight lines
// between heights a metre apart (the road is laid out a metre at a time),
// which is the shape its model is built to. 0 outside it.
float obstacleLift(ObstacleKind k, float x);
// The same for one obstacle, its own shape (Obstacle::variant).
float obstacleLift(const Obstacle& o, float x);
float obstacleLength(const Obstacle& o);
float obstacleHeight(const Obstacle& o);
// A set of rollers' riding line, a height a metre (variant 0: the original
// pair; 1 and up: one of a range of shapes and sizes, all rideable: no
// metre climbs more than 0.34 m).
const std::vector<float>& rollerProfile(int variant);
// The kinds after the rollers: a riding line sampled every kFeatureStep
// metres, for their sharp edges, one of a range by variant. (A rock
// garden's is flat: its line is over its rocks, once they're laid.)
constexpr float kFeatureStep = 0.25f;
const std::vector<float>& featureProfile(ObstacleKind k, int variant);
// Shaped out of the ground (trail_earth.h), not a thing laid on it.
bool obstacleIsEarth(ObstacleKind k);
// Hard-edged: the wheels thump up onto it.
bool obstacleThumps(ObstacleKind k);
// Which way a set of rock steps goes: up along the trail, or down.
inline bool stepsUp(const Obstacle& o) { return o.variant % 2 != 0; }
// What's under the tyres on it: the trail's own ground, or its own surface
// (the soundscape's Surface, and through it the drag on the trainer).
enum class ObstacleGround { Trail, Roots, Rock, Wood };
ObstacleGround obstacleGround(ObstacleKind k);
// How often each kind turns up in a biome, relative to the others.
float obstacleWeight(BiomeId biome, ObstacleKind k);

// The effort an obstacle asks for: how far before it the trail starts to
// steepen, and how far past its end the easier roll-off runs.
constexpr float kObstacleLead = 8, kObstacleRunOut = 13;
// The roll-off's grade, as a share of the bump (and the other way).
constexpr float kObstacleRollOff = 0.35f;
// The grade one obstacle adds at course distance s, percent.
float obstacleGrade(const Obstacle& o, float s);

// Where a stage's obstacles go, from its seed: in sets of two to four of
// a character (flowing: rollers, whoops, tabletops; technical: rock, roots,
// ledges; timber), a breath between one and the next. Where the ride has a
// target power to hold they're there to ride over but ask for no effort
// (bump 0), as are the ones that take none (a drop, a tabletop, a slab). Empty for a road bike or level 0. Uses the
// course's grades as they are before any obstacle is added.
std::vector<Obstacle> planObstacles(const Course& c, const Road& road, const Landform& form);

// Adds the obstacles' efforts to the course's grade (not its height: the
// climbing is the same), and keeps them in c.obstacles.
void addObstacles(Course& c, std::vector<Obstacle> obstacles);
// Lifts the road's centre line over the course's obstacles. Call once the
// land and scenery have been built on the road as it was.
// On a trail, also over the ground's own lumps (trailRough), but not on a
// bridge's deck (form, if given, says where the bridges are).
void liftRoad(Road& road, const Course& c, const Landform* form = nullptr);

// A trail's raw ground under the wheels: how far its lumps (stones, roots,
// a hollow) stand above the smooth line at course distance s, in metres
// (a few centimetres). 0 on a road, and easing off to 0 round the
// obstacles (which bring their own) and the bridges.
float trailRough(const Course& c, float s, const Landform* form = nullptr);

// The obstacle covering s, give or take `pad` metres; null if none.
const Obstacle* obstacleAt(const Course& c, float s, float pad = 0);

// Which obstacles the rider has just reached, for a sound as the wheels
// hit: call each frame with the distance along the stage.
struct ObstacleWatch {
  size_t next = 0;
  float last = -1e9f;
  void newStage() { next = 0, last = -1e9f; }
  // The obstacle whose start was crossed since the last call, or null.
  const Obstacle* update(const Course& c, float s);
};

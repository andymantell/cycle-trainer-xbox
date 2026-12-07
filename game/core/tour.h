// The scenery tour (a card on the ride screen): one unattended ride
// through every biome, each a stage of its own, stopping in turn at the
// things worth looking at on it: an obstacle of each kind, a bridge, a
// river, a village, a gorge, the woods, a balcony road, a summit, a muddy
// stretch, a waterfall, a temple. At each stop the rider is put a little
// way before it and rides past for a few seconds. Every frame is timed, so
// at the end it is also a benchmark of all of it, stop by stop.
//
// Here: the legs, finding a stage's stops, and the sums. Plain logic; the
// stage switching is StageDemo's (stage_demo.h), the screens the game's.
#pragma once
#include <string>
#include <vector>

#include "benchmark.h"
#include "course.h"
#include "workout.h"

struct Stage;

struct TourLeg {
  BiomeId biome = BiomeId::Alpine;
  Bike bike = Bike::Mtb;
  Mode mode = Mode::Rolling;
  unsigned seed = 1;  // fixed, so every tour rides the same places
};

// Every biome on the mountain bike (the game's riding), then a road leg or
// two for the road's own furniture.
const std::vector<TourLeg>& tourLegs();
// The leg's stage: the first of a ride of its spec (full obstacles).
WorkoutSpec tourSpec(const TourLeg& leg);
Course tourCourse(const TourLeg& leg);

struct TourStop {
  float s = 0;        // where the thing is (course distance)
  std::string what;   // "Trail bridge over a stream"
};

constexpr float kTourLead = 35;   // the rider starts this far before a stop
constexpr float kTourDwell = 8;   // seconds at each stop
constexpr int kTourMaxStops = 6;  // per leg

// The stops on a built stage, in order along it: at most kTourMaxStops,
// never fewer than one (somewhere along it, if nothing else). shown: the
// obstacle kinds already seen on the tour (so each kind is shown once or
// twice, not on every leg); updated.
std::vector<TourStop> tourStops(const Stage& st, std::vector<int>* shownObstacles = nullptr);

// Every stretch of the stage that is a kind of place (woods, a gorge, a
// village, ...), as tourStops names them, in order along it and with no
// cap: for going straight to one (the GPU probe).
std::vector<TourStop> tourStretches(const Stage& st);

// One stop's timings.
struct TourTiming {
  std::string leg, what;  // "Alpine", "Log pile"
  BenchStats stats;
};
// About how long the whole tour takes (minutes), for the ride screen.
float tourMinutes();
// The report: every stop's line, each leg's, and all of it.
std::vector<std::string> tourText(const std::vector<TourTiming>& t, bool finished);

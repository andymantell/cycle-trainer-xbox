// Small choices of line on a trail: some of its obstacles have an easier
// way round (a "chicken run"), a narrower path worn by riders who'd rather
// not, off to whichever side the ground lets them. The rider is on the main
// line unless they choose (left or right, as the way round lies). The main
// line pushes back as the obstacle does (obstacle.h); the way round doesn't.
#pragma once
#include "course.h"
#include "road.h"

class Terrain;

constexpr float kWayLead = 10;    // metres before and after the obstacle that the way round leaves and rejoins the trail
constexpr float kWayNotice = 45;  // metres before it leaves that the choice is offered
constexpr float kWayLast = 1.0f;  // and how near is too late

// Which obstacles have a way round, and its line on the land (Road::ways).
// Once the land has its earthworks and the trail its obstacles, before the
// scenery (which keeps off the ways and draws them).
void planWays(const Course& c, Road& road, const Terrain& t);

// The way round whose choice is open to a rider at s (-1: none).
int wayAhead(const Road& road, float s);

// Take way i, or the main line again: the riding line, and the push the
// obstacle gives.
void takeWay(Course& c, Road& road, int i, bool round);

// Feel the trail: how much the ground under the wheels drags. Mud and a
// ford grab the bike, sand and loose stones hold it back, packed dirt and
// boards run free. The rider on screen slows by it, and in hills mode the
// trainer is sent it as a little more grade (1% of rolling resistance pulls
// as hard as a 1% slope), so the legs meet the mud as the picture and the
// tyres' sound do.
//
// What is under the wheels comes from the soundscape (soundscape.h, so the
// feel always agrees with the tyres) and the mud's own map (mud.h). Only on
// a mountain bike, and only where the ride has no target power to hold, as
// the obstacles: a muddy interval would be a longer one. The numbers are
// the game's own, set by feel and not measured.
#pragma once
#include "soundscape.h"

enum FeelLevel { kFeelOff = 0, kFeelGentle = 1, kFeelFull = 2 };

// The rolling resistance the trainer is always told (FtmsTrainer::Options):
// what the ground asks for beyond it goes in the grade.
constexpr float kTrainerCrr = 0.005f;

// Rolling resistance of a mountain bike on this ground. mud: 0 dry .. 1
// deep (Terrain::mudAt); puddle: through water standing in it.
float groundCrr(Surface s, float mud = 0, bool puddle = false);
// As this level feels it: gentle (always, for riders under 14) is half of
// what the ground adds to, or takes off, packed dirt.
float feltCrr(int level, float ground);
// The grade the trainer is sent on top of the road's, percent.
inline float dragGrade(float crr) { return (crr - kTrainerCrr) * 100; }
// The drag after `metres` more on ground of `want`: it comes on over a
// couple of metres, as both wheels get there.
float easeCrr(float crr, float want, float metres);

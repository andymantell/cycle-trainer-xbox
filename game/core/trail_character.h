#pragma once
#include "course.h"

// What a stretch of trail is like to ride, as a trail builder would name it.
// A generated stage has one from end to end, so that no two in a row ride
// the same: it says how the line winds (road.cpp) and which obstacles it
// has, how close together (obstacle.cpp).
enum class TrailCharacter {
  Mixed,       // some of everything: how a trail is laid unless it's one of these
  Flow,        // wide linked bends with berms, rollers, whoops and tabletops
  Tech,        // tight and twisty, over roots, rock and drops
  Switchback,  // a climb folded into stacks of hairpins
};

// The stage's, from its seed. Mixed for a road, a named route's or a real
// place's trail (laid as they are) and a coast path.
TrailCharacter trailCharacter(const Course& c);
// False: every stage Mixed (the GPU probe, whose spots must stay the same from build to build).
extern bool gTrailKinds;
const char* trailCharacterName(TrailCharacter t);  // "Flow trail"; "" for Mixed
const char* trailCharacterNote(TrailCharacter t);  // what to expect of it

// How much likelier each kind of set is on it: dug humps, roots and rock,
// timber (planObstacles' sets); and the gaps between sets, times the usual.
struct CharacterMix {
  float set[3] = {1, 1, 1};
  float gap = 1;
  int most = 0;  // more obstacles to a set than usual, at most
};
CharacterMix characterMix(TrailCharacter t);

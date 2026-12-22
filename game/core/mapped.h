// What a real place's map has that no model stands in for, made in code
// at its mapped size (scenery.cpp puts it on the land): a farm's
// buildings, a tor, a footbridge and the old clam beside it.
//
// After photos of Lustleigh Cleave (Wikimedia Commons, Geograph, and the
// sites named in tools/places/README.md); what a photo didn't show is a
// guess, said so where it is made.
// No GL: safe anywhere.
#pragma once
#include <cstdint>
#include <functional>
#include <string>

#include "meshes.h"
#include "road.h"

class Terrain;
struct Bridge;

// A piece near to and far off.
struct MappedPiece {
  Soup full, lite;
};

// A building of w by d metres (w along its own x), standing at `at` (y:
// the lowest ground under it) turned by yaw as place() turns a model.
// style: "thatched_house", "thatched_barn", "barn" and "shed" (slated).
// rise: how much higher the highest ground under it is than the lowest.
// stacks: a house's chimneys, at its -x end (1), its +x end (2) or both (3).
MappedPiece mappedBuilding(const std::string& style, float w, float d, Vector3 at, float yaw, float rise, uint32_t seed, int stacks = 3);

// A Dartmoor tor: weathered granite in stacks, each a few rounded slabs
// lying level one on another (the joints of the rock), some slipped.
// ground(x, z): the land's height.
MappedPiece granitePile(Vector3 at, float spread, int stacks, uint32_t seed, const std::function<float(float, float)>& ground,
                        const Road* keepOff);

// Clam Bridge as rebuilt in 2007: a timber footbridge with post-and-rail
// sides in two spans on granite piers. The deck is where the road is.
MappedPiece timberFootbridge(const Bridge& b, const Road& road, const Terrain& t);

// The clam itself: two tree trunks end to end over the river, flattened
// on top and grooved for the feet, on boulders, a pole handrail on the
// `rail` side (+1: right of a to b).
MappedPiece logClam(Vector3 a, Vector3 b, float rail, const Terrain& t);

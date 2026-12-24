// The trees' leaves close to the camera. A tree's foliage is painted sprays
// on flat cards (tools/plants), one to three metres across. A few metres
// from the rider the cards show: every leaf of a spray lies in one plane,
// and a card seen nearly edge on smears its leaves into streaks. So the
// nearest trees are drawn with each card laid out as its clumps of leaf
// (tools/plants/leaf_patches.py finds them in the atlas), each hung from its
// twig, tilted and folded its own way: the leaves face all ways and stand in
// front of one another. Made from the model as it is, when it goes to the
// GPU (Detail::queueUpload), so the models carry nothing more.
#pragma once
#include <cstdint>

#include "meshes.h"

// Whether a vertex material is a tree's atlas (its cards fade edge on), and
// whether its cards are laid out as clumps close to. (Not the cherries':
// their blossom fills the card from side to side, so a clump's straight
// edges cut through it, and it looked worse than the card.)
bool hasLeafSprays(uint8_t material);
bool hasLeafClumps(uint8_t material);
// The model with its cards as clumps; the bark and all else as it was.
Soup leafSprays(const Soup& tree);

// Off for an A/B (--leaves new|cards; the probe's "leaves on flat cards"):
// the clumps, and the fading of a card seen edge on (world.hlsli leafEdge).
extern bool gLeafSprays, gLeafEdgeFade;
// Each clump turning on its twig in the one wind (detail.hlsli leafFlutter): --leaf-flutter off.
extern bool gLeafFlutter;
// The furthest that carries a leaf, metres: the most a clump turns (the
// shader's sum at its strongest), times the longest clump's reach from its
// twig, on the largest tree. On top of the crown's own sway (wind.h
// kSwayMost), so what is culled keeps both outside the picture (geo_cull.cpp,
// Detail::draw).
constexpr float kFlutterTurn = 0.336f;
constexpr float kFlutterMost = 0.55f;

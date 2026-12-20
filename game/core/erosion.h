// Gullies and spurs worn into the land, without simulating the water.
//
// Real hillsides aren't smooth noise: rain running off them cuts gullies
// straight down the fall line, the gullies branch as they climb towards
// the ridges, and the ground left standing between them makes spurs and
// sharp ridgelines. That pattern of drainage is most of what makes land
// read as land from a distance, and the generated hills had none of it.
//
// This is a filter over any height function that knows its own slope,
// after the idea in Rune Skovbo Johansen's "Fast and Gorgeous Erosion
// Filter" (2026, itself after Clay John and Felix Westin): at each point,
// stripes run along the fall line (cosine waves across it), each cell of a
// grid giving its own phase from a pivot point of its own, blended with the
// neighbouring cells' so no seams show. The stripes' troughs are gullies.
// Each octave half the size of the last lays its stripes along the slope
// left by the ones before, so the small gullies run into the big ones,
// branching. Every point is worked out on its own: any part of the land,
// near or far, the same wherever it's asked for. (This is our own code
// from the published description, not a port of his.)
//
// The gullies are as deep as the slope and their spacing make them (a
// gentle moor gets shallow runnels, a mountainside deep ravines), and none
// on the flat.
#pragma once
#include <cstdint>

#include "rl.h"

struct ErosionParams {
  float spacing = 480;  // the biggest gullies' spacing, metres
  int octaves = 4;      // each half the spacing of the last (60 m the smallest: smaller made the fields and walls too lumpy to lie on)
  // How far apart the land's points are where it's asked for: gullies
  // too small for them to draw are left out (they'd only make jaggies).
  float sample = 3;
  float depth = 0.15f;  // a gully's depth, of its spacing times the slope (rise over run)
  float gain = 0.7f;    // each smaller octave's depth for its size, of the last's
  float detail = 1.5f;  // how freely each smaller octave cuts into the last's sides (more: more of them)
  float slopeFull = 0.6f;  // the slope at which they're cut fully (less below it, none on the flat)
};

struct Eroded {
  float dh = 0;           // the height to add: 0 or less (the gullies are cut, the spurs left)
  Vector2 grad{0, 0};     // the slope after (x, z), for the caller's normals if it wants
  float crease = 0;       // -1 on a spur's crest .. 1 down a gully's floor (the biggest octave's mostly)
};

// At (x, z) where the land's slope (d height / dx, d height / dz) is grad.
Eroded erode(float x, float z, Vector2 grad, uint32_t seed, const ErosionParams& p = {});

// On (--erosion on, the default): the generated land and the country
// round it are worn as above; off: smooth, as before.
extern bool gErosion;

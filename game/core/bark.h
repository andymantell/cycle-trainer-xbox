// Made by tools/plants/bark_strips.py: don't edit by hand.
// The trees' photo-scanned bark strips (build_utah.scan_bark): world_ps draws their texels
// from the full-size scan, a layer of the photo-material arrays (core/material.h
// kMaterialLibrary "bark_*"), mapped as scan_bark laid it in, with relief near the camera.
#pragma once

struct BarkStrip {
  const char* atlas;   // core/material.h kPlantAtlases
  float rect[4];       // its strip in the atlas: u0, v0, u1, v1
  const char* layer;   // core/material.h kMaterialLibrary
  float vScale;        // the scan's height that the strip's height stands for (below 0: drawn in grey)
  float depth;         // metres the bark's height map spans (its relief)
  float k[3];          // linear colour scale: the scan's mean (in grey: its luminance) to the strip's
};

constexpr BarkStrip kBarkStrips[] = {
    {"autumn", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_oak", 0.51733f, 0.0250f, {0.9432f, 1.0413f, 1.2005f}},
    {"autumn", {0.125000f, 0.000000f, 0.187500f, 1.000000f}, "bark_maple", 1.81885f, 0.0150f, {0.7952f, 0.7368f, 0.6122f}},
    {"autumn", {0.062500f, 0.000000f, 0.125000f, 1.000000f}, "bark_beech", -0.87817f, 0.0030f, {3.8196f, 3.9708f, 3.5180f}},
    {"autumn", {0.187500f, 0.000000f, 0.250000f, 1.000000f}, "bark_hornbeam", -2.12207f, 0.0060f, {1.2624f, 1.3040f, 1.1368f}},
    {"spring", {0.000000f, 0.000000f, 0.046875f, 0.500000f}, "bark_oak", 0.25854f, 0.0250f, {0.9232f, 1.0224f, 1.1761f}},
    {"spring", {0.093750f, 0.000000f, 0.140625f, 0.500000f}, "bark_maple", 0.90967f, 0.0150f, {0.7910f, 0.7306f, 0.6056f}},
    {"spring", {0.187500f, 0.000000f, 0.234375f, 0.500000f}, "bark_hawthorn", 0.74902f, 0.0150f, {1.2562f, 1.5378f, 1.6744f}},
    {"spring", {0.046875f, 0.000000f, 0.093750f, 0.500000f}, "bark_beech", -0.43896f, 0.0030f, {3.7151f, 3.9333f, 3.3725f}},
    {"spring", {0.140625f, 0.000000f, 0.187500f, 0.500000f}, "bark_hornbeam", -1.06104f, 0.0060f, {1.2271f, 1.2872f, 1.1111f}},
    {"pine", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_pine", 2.12207f, 0.0250f, {0.6646f, 0.7380f, 0.9099f}},
    {"sakura", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_sakura", 1.17285f, 0.0040f, {0.3073f, 0.2630f, 0.3242f}},
    {"med", {0.101562f, 0.000000f, 0.156250f, 1.000000f}, "bark_pine", 1.14600f, 0.0250f, {1.5097f, 1.0433f, 0.8530f}},
    {"med", {0.000000f, 0.000000f, 0.046875f, 1.000000f}, "bark_cedar", 0.74902f, 0.0120f, {2.3984f, 3.2718f, 4.7310f}},
    {"japan", {0.039062f, 0.000000f, 0.101562f, 1.000000f}, "bark_cedar", 1.06104f, 0.0120f, {2.6299f, 1.7089f, 1.7957f}},
    {"snowpine", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_pine", 2.65234f, 0.0250f, {0.7451f, 0.8194f, 0.9846f}},
    {"hedge", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_hawthorn", 2.31494f, 0.0150f, {1.2588f, 1.5413f, 1.6817f}},
};
constexpr int kBarkStripCount = int(sizeof kBarkStrips / sizeof kBarkStrips[0]);

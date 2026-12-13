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
  int wraps;           // how many times the strip goes round its trunk (1, 2, 4 or 8)
};

constexpr BarkStrip kBarkStrips[] = {
    {"autumn", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_oak", 0.51733f, 0.0250f, {0.9432f, 1.0413f, 1.2005f}, 1},
    {"autumn", {0.125000f, 0.000000f, 0.187500f, 1.000000f}, "bark_maple", 1.81885f, 0.0150f, {0.7952f, 0.7368f, 0.6122f}, 1},
    {"autumn", {0.062500f, 0.000000f, 0.125000f, 1.000000f}, "bark_beech", -0.87817f, 0.0030f, {3.8196f, 3.9708f, 3.5180f}, 1},
    {"autumn", {0.187500f, 0.000000f, 0.250000f, 1.000000f}, "bark_hornbeam", -2.12207f, 0.0060f, {1.2624f, 1.3040f, 1.1368f}, 1},
    {"spring", {0.000000f, 0.000000f, 0.046875f, 0.500000f}, "bark_oak", 0.25854f, 0.0250f, {0.9232f, 1.0224f, 1.1761f}, 1},
    {"spring", {0.093750f, 0.000000f, 0.140625f, 0.500000f}, "bark_maple", 0.90967f, 0.0150f, {0.7910f, 0.7306f, 0.6056f}, 1},
    {"spring", {0.187500f, 0.000000f, 0.234375f, 0.500000f}, "bark_hawthorn", 0.74902f, 0.0150f, {1.2562f, 1.5378f, 1.6744f}, 1},
    {"spring", {0.046875f, 0.000000f, 0.093750f, 0.500000f}, "bark_beech", -0.43896f, 0.0030f, {3.7151f, 3.9333f, 3.3725f}, 1},
    {"spring", {0.140625f, 0.000000f, 0.187500f, 0.500000f}, "bark_hornbeam", -1.06104f, 0.0060f, {1.2271f, 1.2872f, 1.1111f}, 1},
    {"pine", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_pine", 2.12207f, 0.0250f, {0.6646f, 0.7380f, 0.9099f}, 1},
    {"sakura", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_sakura", 1.17285f, 0.0040f, {0.3073f, 0.2630f, 0.3242f}, 1},
    {"med", {0.101562f, 0.000000f, 0.156250f, 1.000000f}, "bark_pine", 1.14600f, 0.0250f, {1.5097f, 1.0433f, 0.8530f}, 1},
    {"med", {0.000000f, 0.000000f, 0.046875f, 1.000000f}, "bark_cedar", 0.74902f, 0.0120f, {2.3984f, 3.2718f, 4.7310f}, 1},
    {"med", {0.046875f, 0.000000f, 0.101562f, 1.000000f}, "bark_rough", 1.27344f, 0.0200f, {0.5122f, 0.5261f, 0.7082f}, 1},
    {"japan", {0.039062f, 0.000000f, 0.101562f, 1.000000f}, "bark_cedar", 1.06104f, 0.0120f, {2.6299f, 1.7089f, 1.7957f}, 1},
    {"snowpine", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_pine", 2.65234f, 0.0250f, {0.7451f, 0.8194f, 0.9846f}, 1},
    {"hedge", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_hawthorn", 2.31494f, 0.0150f, {1.2588f, 1.5413f, 1.6817f}, 1},
    {"broadleaf", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_sycamore", -1.49805f, 0.0080f, {2.9603f, 2.4254f, 1.9444f}, 1},
    {"broadleaf", {0.093750f, 0.000000f, 0.187500f, 1.000000f}, "bark_beech", -0.84888f, 0.0030f, {3.8200f, 3.9736f, 3.5124f}, 1},
    {"broadleaf", {0.187500f, 0.000000f, 0.281250f, 1.000000f}, "bark_sakura", 2.31494f, 0.0040f, {0.7959f, 0.9187f, 1.0297f}, 1},
    {"juniper", {0.000000f, 0.000000f, 0.187500f, 1.000000f}, "bark_stringy", -1.69775f, 0.0150f, {3.4870f, 2.7271f, 2.0886f}, 1},
    {"pinyon", {0.000000f, 0.000000f, 0.187500f, 1.000000f}, "bark_pine", 1.49805f, 0.0250f, {0.7520f, 0.7660f, 0.9012f}, 1},
    {"tropic", {0.000000f, 0.000000f, 0.039062f, 1.000000f}, "bark_palm", 1.11401f, 0.0060f, {0.6707f, 0.7019f, 0.6619f}, 1},
    {"savanna", {0.000000f, 0.000000f, 0.054688f, 1.000000f}, "bark_rough", 1.27344f, 0.0200f, {0.3382f, 0.2742f, 0.3069f}, 1},
    {"savanna", {0.054688f, 0.000000f, 0.242188f, 1.000000f}, "bark_hornbeam", -1.12354f, 0.0060f, {1.7229f, 1.3609f, 1.1380f}, 4},
    {"jungle", {0.000000f, 0.000000f, 0.062500f, 1.000000f}, "bark_beech", -0.53052f, 0.0030f, {1.6759f, 1.5606f, 0.9501f}, 1},
    {"jungle", {0.062500f, 0.000000f, 0.156250f, 1.000000f}, "bark_beech", -0.76392f, 0.0030f, {2.0729f, 2.0878f, 1.4363f}, 2},
    {"rainforest", {0.000000f, 0.000000f, 0.085938f, 1.000000f}, "bark_hornbeam", -7.63965f, 0.0060f, {0.6417f, 0.5815f, 0.3500f}, 4},
    {"bushland", {0.000000f, 0.000000f, 0.035156f, 1.000000f}, "bark_rough", 2.58643f, 0.0200f, {0.3485f, 0.3162f, 0.4034f}, 1},
    {"bushland", {0.035156f, 0.000000f, 0.097656f, 1.000000f}, "bark_sycamore", -1.32617f, 0.0080f, {3.5125f, 2.9534f, 2.1420f}, 1},
    {"bushland", {0.097656f, 0.000000f, 0.179688f, 1.000000f}, "bark_fever", -2.12207f, 0.0020f, {4.9822f, 5.0588f, 1.0358f}, 1},
    {"woodfloor", {0.937500f, 0.000000f, 1.000000f, 0.625000f}, "bark_rough", 5.41113f, 0.0200f, {0.5046f, 0.5151f, 0.5432f}, 1},
    {"woodfloor", {0.718750f, 0.906250f, 0.781250f, 1.000000f}, "bark_rough", 0.58350f, 0.0200f, {0.4191f, 0.3512f, 0.3783f}, 1},
    {"woodfloor", {0.781250f, 0.906250f, 0.828125f, 1.000000f}, "bark_oak", 0.31836f, 0.0250f, {0.9965f, 1.0247f, 1.1812f}, 1},
    {"lapland", {0.000000f, 0.000000f, 0.046875f, 0.500000f}, "bark_pine", -1.06104f, 0.0250f, {0.9952f, 0.7299f, 0.5890f}, 1},
    {"lapland", {0.046875f, 0.000000f, 0.093750f, 0.500000f}, "bark_pine", 5.10596f, 0.0250f, {1.5805f, 1.2226f, 1.1263f}, 1},
    {"lapland", {0.093750f, 0.000000f, 0.140625f, 0.500000f}, "bark_pine", -7.23340f, 0.0250f, {4.1119f, 1.3553f, 0.3797f}, 1},
    {"rotorua", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_redwood", -9.54932f, 0.0300f, {2.8701f, 1.0376f, 0.5148f}, 5},
    {"rotorua", {0.093750f, 0.000000f, 0.140625f, 1.000000f}, "bark_pine", 12.27783f, 0.0250f, {0.7764f, 0.8438f, 1.0000f}, 3},
    {"rotorua", {0.140625f, 0.000000f, 0.171875f, 0.500000f}, "bark_stringy", -3.50146f, 0.0150f, {4.4199f, 3.2739f, 2.3554f}, 1},
    {"oak", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_oak", 0.88428f, 0.0250f, {0.9405f, 1.0398f, 1.1923f}, 1},
    {"beech", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_beech", -0.88428f, 0.0030f, {3.7221f, 3.8170f, 3.5356f}, 1},
    {"hornbeam", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_hornbeam", -1.76855f, 0.0060f, {1.2300f, 1.2939f, 1.1081f}, 1},
    {"maple", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_rough", 1.76855f, 0.0200f, {0.5918f, 0.5588f, 0.7247f}, 1},
    {"oakau", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_oak", 0.88428f, 0.0250f, {0.9403f, 1.0384f, 1.1923f}, 1},
    {"beechau", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_beech", -0.88428f, 0.0030f, {3.7221f, 3.8170f, 3.5356f}, 1},
    {"hornbeamau", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_hornbeam", -1.76855f, 0.0060f, {1.2300f, 1.2939f, 1.1081f}, 1},
    {"mapleau", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_rough", 1.76855f, 0.0200f, {0.5918f, 0.5588f, 0.7247f}, 1},
    {"sequoia", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_redwood", 1.76855f, 0.0300f, {1.7231f, 1.2102f, 1.0959f}, 1},
    {"radiata", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_pine", 1.76855f, 0.0250f, {0.7355f, 0.8636f, 1.1027f}, 1},
    {"kunzea", {0.000000f, 0.000000f, 0.093750f, 1.000000f}, "bark_stringy", -1.76855f, 0.0150f, {3.8150f, 3.1882f, 2.6190f}, 1},
};
constexpr int kBarkStripCount = int(sizeof kBarkStrips / sizeof kBarkStrips[0]);

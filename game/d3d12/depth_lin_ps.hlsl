// The shadow maps' cut-outs read with one plain filtered sample (depth_ps
// with the 8x anisotropic filter is kept to time against: the leaf cards
// lie at every angle to the sun, where that filter reads the most).
#define CUTOUT_LINEAR 1
#include "depth_ps.hlsl"

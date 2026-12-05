// The far trees' impostors (world.hlsli impostorCorner): the world's
// vertex shader turning each square to the camera. A pipeline of their own
// (renderer.cpp), so world_vs/world_ps carry none of it.
#define IMPOSTOR_PASS 1
#include "world_vs.hlsl"

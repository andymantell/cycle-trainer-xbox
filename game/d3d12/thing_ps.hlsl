// What stands on the land with no plant's texture on it (a boulder, a wall's
// stones, a far house): world_ps without the land's own work or the plants'.
// Only for meshes with none of either (renderer.cpp MeshLook::Things).
#define THING_PASS 1
#include "world_ps.hlsl"

// Shadow-map pass: the same sway as the world, so shadows move with the trees.
#include "world.hlsli"
float4 main(VIn v) : SV_Position { return mul(viewProj, swayed(v.pos, v.col.a)); }

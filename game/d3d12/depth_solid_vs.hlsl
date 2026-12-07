// Shadow-map pass, for what has no cut-outs (the land: SceneSink::setSolid):
// the position alone, and no pixel shader after it, so the GPU writes depth
// at its fastest.
#include "world.hlsli"

float4 main(VIn v) : SV_Position { return mul(viewProj, swayed(v.pos, v.col.a)); }

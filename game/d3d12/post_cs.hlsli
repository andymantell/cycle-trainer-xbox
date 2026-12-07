// The compute passes after the scene (AO, the resolve, bloom, exposure,
// blur, composite): post.hlsli's constants (a..f), textures and tone curve,
// four more textures, and 8 x 8 thread groups. Each pass's table has 8
// textures (t0..t7) and 2 outputs (u0, u1), the compute root signature's.
// They run on the compute queue, overlapping the next frame's shadow maps
// and scene (renderer.cpp, "async compute").
#include "post.hlsli"
Texture2D tex4 : register(t4);
Texture2D tex5 : register(t5);
Texture2D tex6 : register(t6);
Texture2D tex7 : register(t7);
#define GROUP 8

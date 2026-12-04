// The lit world's constants and the wind, shared by world_vs, world_ps and
// depth_vs. From cycle-trainer's world.vs, world.fs and depth.vs (GLSL).
// Matrices arrive as raymath lays them out in memory: row_major here, and
// mul(M, v) with column vectors, as in GLSL.
cbuffer Frame : register(b0) {
  row_major float4x4 viewProj;  // this pass's: the camera's, or a shadow map's (D3D clip space)
  row_major float4x4 cascadeVP[3];  // the sun's shadow maps: near, middle, the whole block
  float4 cascadeBias;   // one metre in each map's depth
  float4 cascadeTexel;  // each map's texel in metres; 0: that map isn't in use
  float3 sunDir;      float time;
  float3 sunColor;    float shadowTexel;  // 1 / shadow map size
  float3 skyColor;    float framePad0;
  float3 groundColor; float glow;         // night: how much of their own light the brightest colours give
  float3 fogColor;    float fogStart;
  float3 camPos;      float fogEnd;
  float4 horizon;     // xy: centre (x, z); z, w: haze from, haze full
  float4 peek;        // xyz: the rider; w: metres (0: off)
  float4 matScale[2]; // per material layer: 1 / its tile size in metres
  float materials;    // 1 once the photo materials are loaded
  float sunAz;        // the sun's bearing, for the sky table
  float night;        // 1: the biome's own sky colours (no table)
  float plants;       // 1 once the plant textures are loaded
  float3 skyScale;    // the sky table's radiance to this biome's sky
  float varnish;      // desert varnish: dark streaks down steep rock, 0..1
  // Temporal antialiasing (taa_ps): last frame's view-projection and time,
  // for each pixel's motion, and this frame's offset (clip space, x y).
  row_major float4x4 prevViewProj;
  float2 jitter;
  float prevTime;
  float framePad3;
};

cbuffer Draw : register(b1) {
  row_major float4x4 model;
  float water;        // 1 while drawing the lakes
  float smoothShade;  // 1 while drawing land that has a normal per vertex
  float ghost;        // > 0 while drawing the ghost rider: how solid it is
  float drawPad;
  row_major float4x4 prevModel;  // last frame's (the same, for what didn't move)
};

struct VIn {
  float3 pos : POSITION;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  uint4 mat : MATERIAL;  // x: the photo material (core/material.h), 0 none
  float2 uv : TEXCOORD;  // the textured plants' own (0 for the rest)
};

// The textured plants (core/material.h: material kPlantMaterial on), a
// layer each: colour with the cut-out in alpha (sRGB), normal (x, y), and
// surface (r roughness, g how much light comes through, b occlusion).
Texture2DArray plantAlbedo : register(t5);
Texture2DArray plantNormal : register(t6);
Texture2DArray plantSurface : register(t7);
static const uint kPlantMaterial = 8;

// A vertex's alpha below 1 says how much the wind sways it (tree tops, bushes).
float4 swayedAt(float3 p, float alpha, float4x4 m, float t) {
  float4 world = mul(m, float4(p, 1.0));
  float sway = 1.0 - alpha;
  world.xz += sway * 0.22 * float2(sin(t * 1.5 + world.x * 0.31 + world.z * 0.17),
                                   cos(t * 1.2 + world.z * 0.27 + world.x * 0.11));
  return world;
}
float4 swayed(float3 p, float alpha) { return swayedAt(p, alpha, model, time); }

// The tone curve: linear HDR in, sRGB out, and its inverse. A Reinhard-like
// rise (1.6 c / (c + 0.75): the colours were tuned against it) that, past
// 0.8, rolls off smoothly towards white instead of clipping at c = 1.25,
// so bright skies and sunlit rock keep some shape (and highlights lose
// their colour as film does). untoned() takes a display colour back to the
// light that shows as it (for colours given as they should look).
static const float kToneKnee = 0.8;
float3 toned(float3 c) {
  float3 y = max(c, 0.0) / (max(c, 0.0) + 0.75) * 1.6;
  float3 over = max(y - kToneKnee, 0.0);
  y = min(y, kToneKnee) + (1.0 - kToneKnee) * (1.0 - exp(-over / (1.0 - kToneKnee)));
  return pow(y, 1.0 / 2.2);
}
float3 untoned(float3 linearDisplay) {
  float3 f = clamp(linearDisplay, 0.0, 0.99);
  float3 over = max(f - kToneKnee, 0.0);
  float3 y = min(min(f, kToneKnee) - (1.0 - kToneKnee) * log(1.0 - over / (1.0 - kToneKnee)), 1.55);
  return 0.75 * y / (1.6 - y);
}
// (The same as post.hlsli's, and renderer.cpp's untone.)

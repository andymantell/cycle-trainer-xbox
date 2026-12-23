// The full-screen passes: the sky behind the scene, the blur and the
// composite. One triangle covering the target; uv runs top down.
cbuffer Post : register(b0) {
  float4 a;  // blur: step.xy;   composite: texel.xy, focusY, bandHalf
  float4 b;  // composite: fade, badge size (px), bloom amount, FXAA (1) or not (0)
  float4 c;  // composite: badge colour, sharpening (without FXAA)
  float4 d, e, f;  // the sky's (sky_ps); composite: shadow tint + amount, highlight tint
  // The weather's. sky_ps: xa the cloud cover, the mist (thickness, floor,
  // depth), xb.x the camera's height. composite_cs: the falling rain.
  float4 xa, xb, xc, xd;
  float4 xe, xf;  // sky_ps: xe.x 1: a front is about (cloud_shape.hlsli CloudSky)
};
Texture2D tex0 : register(t0);
Texture2D tex1 : register(t1);
Texture2D tex2 : register(t2);  // composite: the bloom
Texture2D tex3 : register(t3);  // composite: the exposure (one texel)
SamplerState linearClamp : register(s0);

struct PIn {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

#include "tone.hlsli"  // toned(), untoned(), and the filmic curve

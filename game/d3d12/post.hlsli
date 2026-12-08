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
// (The same as world.hlsli's, and renderer.cpp's untone.)

// The full-screen passes: the sky behind the scene, the blur and the
// composite. One triangle covering the target; uv runs top down.
cbuffer Post : register(b0) {
  float4 a;  // sky: top colour, rgb;   blur: step.xy;   composite: texel.xy, focusY, bandHalf
  float4 b;  // sky: horizon colour;    composite: fade, badge size (px), 0, 0
  float4 c;  // sky: horizon y (px), height (px);   composite: badge colour
};
Texture2D tex0 : register(t0);
Texture2D tex1 : register(t1);
SamplerState linearClamp : register(s0);

struct PIn {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
};

// The tone curve (as world.hlsli's): linear HDR in, sRGB out; and back.
float3 toned(float3 c) { return pow(saturate(c / (c + 0.75) * 1.6), 1.0 / 2.2); }
float3 untoned(float3 linearDisplay) {
  float3 f = min(linearDisplay, 1.5);
  return 0.75 * f / (1.6 - f);
}

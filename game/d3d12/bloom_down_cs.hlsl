// Bloom, down: one level of the chain from the one above it, with the
// 13-tap filter from Jimenez, "Next generation post processing in Call of
// Duty: Advanced Warfare" (SIGGRAPH 2014): five overlapping 2x2 boxes,
// the centre one weighted 0.5 and the four corners 0.125 each.
// a.xy: the source's texel size; a.z > 0.5: the first level, where each
// box is weighted by 1 / (1 + luminance) (Karis) so a few very bright
// pixels don't flicker as they move. c.xy: this level's texel size.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);

float3 src(float2 uv) { return min(tex0.SampleLevel(linearClamp, uv, 0).rgb, 256.0); }
float karis(float3 v) { return 1.0 / (1.0 + dot(v, float3(0.2126, 0.7152, 0.0722))); }

float4 down(float2 uv) {
  float2 x = a.xy;
  float3 A = src(uv + x * float2(-2, -2)), B = src(uv + x * float2(0, -2)), C = src(uv + x * float2(2, -2));
  float3 D = src(uv + x * float2(-1, -1)), E = src(uv + x * float2(1, -1));
  float3 F = src(uv + x * float2(-2, 0)), G = src(uv), H = src(uv + x * float2(2, 0));
  float3 I = src(uv + x * float2(-1, 1)), J = src(uv + x * float2(1, 1));
  float3 K = src(uv + x * float2(-2, 2)), L = src(uv + x * float2(0, 2)), M = src(uv + x * float2(2, 2));
  float3 box0 = (D + E + I + J) * 0.25;
  float3 box1 = (A + B + F + G) * 0.25, box2 = (B + C + G + H) * 0.25;
  float3 box3 = (F + G + K + L) * 0.25, box4 = (G + H + L + M) * 0.25;
  if (a.z > 0.5) {
    float w0 = karis(box0) * 0.5, w1 = karis(box1) * 0.125, w2 = karis(box2) * 0.125;
    float w3 = karis(box3) * 0.125, w4 = karis(box4) * 0.125;
    return float4((box0 * w0 + box1 * w1 + box2 * w2 + box3 * w3 + box4 * w4) / (w0 + w1 + w2 + w3 + w4), 1.0);
  }
  return float4(box0 * 0.5 + (box1 + box2 + box3 + box4) * 0.125, 1.0);
}

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int2 size = int2(1.0 / c.xy + 0.5);
  if (any(int2(id.xy) >= size)) return;
  out0[id.xy] = down((float2(id.xy) + 0.5) * c.xy);
}

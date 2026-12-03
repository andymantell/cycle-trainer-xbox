// Bloom, up: the level below, spread with a 3x3 tent and blended into
// this one (the pipeline blends by the alpha returned: a.z, how much of
// the wider glow to keep). Run from the smallest level up, the first level
// ends as a mix of every width of glow, about as bright as the scene.
// a.xy: the source's texel size.
#include "post.hlsli"

float3 src(float2 uv) { return tex0.SampleLevel(linearClamp, uv, 0).rgb; }

float4 main(PIn i) : SV_Target {
  float2 x = a.xy, uv = i.uv;
  float3 s = src(uv) * 4.0;
  s += (src(uv + float2(-x.x, 0)) + src(uv + float2(x.x, 0)) + src(uv + float2(0, -x.y)) + src(uv + float2(0, x.y))) * 2.0;
  s += src(uv - x) + src(uv + x) + src(uv + float2(-x.x, x.y)) + src(uv + float2(x.x, -x.y));
  return float4(s / 16.0, a.z);
}

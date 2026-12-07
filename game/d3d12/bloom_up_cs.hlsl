// Bloom, up: the level below, spread with a 3x3 tent and blended into
// this one (by a.z, how much of the wider glow to keep), into this
// level's own target on the way up. Run from the smallest level up, the
// first level ends as a mix of every width of glow, about as bright as the scene.
// a.xy: the source's texel size; c.xy this level's.
// t0: the level below (on its way up); t1: this level on the way down.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);

float3 src(float2 uv) { return tex0.SampleLevel(linearClamp, uv, 0).rgb; }

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int2 size = int2(1.0 / c.xy + 0.5);
  if (any(int2(id.xy) >= size)) return;
  float2 x = a.xy, uv = (float2(id.xy) + 0.5) * c.xy;
  float3 s = src(uv) * 4.0;
  s += (src(uv + float2(-x.x, 0)) + src(uv + float2(x.x, 0)) + src(uv + float2(0, -x.y)) + src(uv + float2(0, x.y))) * 2.0;
  s += src(uv - x) + src(uv + x) + src(uv + float2(-x.x, x.y)) + src(uv + float2(x.x, -x.y));
  out0[id.xy] = float4(lerp(tex1.Load(int3(id.xy, 0)).rgb, s / 16.0, a.z), 1.0);
}

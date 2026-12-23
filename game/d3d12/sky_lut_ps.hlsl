// The sky-view table (atmosphere.hlsli), one texel per direction, filled
// once a frame at a small size. a.xyz: towards the sun; a.w: its bearing.
// b on: the repeatedly scattered light at eight heights (atmosphere.hlsli).
#include "post.hlsli"
#include "atmosphere.hlsli"
float4 main(PIn i) : SV_Target {
  float3 dir = lutDirection(i.uv, a.w);
  float3 bounce[kBounceRows] = {b.xyz, c.xyz, d.xyz, e.xyz, f.xyz, xa.xyz, xb.xyz, xc.xyz};
  return float4(skyRadiance(dir, normalize(a.xyz), bounce), 1.0);
}

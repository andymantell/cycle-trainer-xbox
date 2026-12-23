// The sky-view table (atmosphere.hlsli), one texel per direction, filled
// once a frame at a small size. a.xyz: towards the sun; a.w: its bearing.
#include "post.hlsli"
#include "atmosphere.hlsli"
float4 main(PIn i) : SV_Target {
  float3 dir = lutDirection(i.uv, a.w);
  return float4(skyRadiance(dir, normalize(a.xyz)), 1.0);
}

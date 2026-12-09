// Bakes the volumetric clouds' weather map once, at the first frame
// (cloud_shape.hlsli cloudMapTexel): a.y its size.
#include "cloud_shape_stubs.hlsli"
#include "cloud_shape.hlsli"
cbuffer Post : register(b0) { float4 a; };
RWTexture2D<float4> outTex : register(u0);
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint n = uint(a.y);
  if (id.x >= n || id.y >= n) return;
  outTex[id.xy] = cloudMapTexel((float2(id.xy) + 0.5) / float(n));
}

// Bakes the volumetric clouds' 3D noise once, at the first frame
// (cloud_shape.hlsli): a.x 0 the 128^3 shape texture, 1 the 32^3 detail;
// a.y its size. One thread per texel: y runs through the slices (y + n z).
#include "cloud_shape_stubs.hlsli"
#include "cloud_shape.hlsli"
cbuffer Post : register(b0) { float4 a; };
RWTexture3D<float4> outTex : register(u0);
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint n = uint(a.y);
  uint3 t = uint3(id.x, id.y % n, id.y / n);
  if (t.x >= n || t.z >= n) return;
  float3 uvw = (float3(t) + 0.5) / float(n);
  outTex[t] = a.x < 0.5 ? cloudShapeVoxel(uvw) : cloudDetailVoxel(uvw);
}

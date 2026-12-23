// The tiles' meshes, by clusters of 64 triangles (core/geo_cull.h): the
// indices of each cluster this pass can see are copied into the draw's own
// index buffer, and the draw counts them. The vertices stay where they are.
//
// A thread takes a cluster.
#include "cull.hlsli"

static const uint kClusterBytes = 384;  // 192 indices of 16 bits

cbuffer Run : register(b1) {
  uint indexAt;   // in the mesh's buffer, bytes: its indices, whole clusters of them (the last filled up)
  uint ballsAt;   // and the clusters' balls
  uint clusters;  // how many
  uint to;        // the draw's place in `indices`, bytes
  uint argsAt;    // and its arguments
};
ByteAddressBuffer mesh : register(t0);
RWByteAddressBuffer indices : register(u0);
RWByteAddressBuffer args : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= clusters) return;
  const float4 ball = asfloat(mesh.Load4(ballsAt + id.x * 16));
  if (!ballKept(ball.xyz, ball.w + swayPad(ball.xyz, ball.w))) return;
  uint n;
  args.InterlockedAdd(argsAt, 192, n);
  const uint from = indexAt + id.x * kClusterBytes, out0 = to + n * 2;
  [loop] for (uint i = 0; i < kClusterBytes; i += 16) indices.Store4(out0 + i, mesh.Load4(from + i));
}

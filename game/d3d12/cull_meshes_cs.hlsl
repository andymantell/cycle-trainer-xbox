// The world's own meshes in patches (core/mesh_patches.h: the land, the
// scenery's tiles, the bike and the rider): of one mesh's patches at every
// level of detail, those only just fine enough for where the camera is, that
// this pass can see. As cull_patches_cs does for a model's instances; the
// CPU's twin of the choice: core/patches.cpp patchDrawn.
//
// A thread takes a patch.
#include "cull.hlsli"

static const uint kPatchBytes = 80;   // core/patches.h Patch
static const uint kIndexBytes = 384;  // 192 indices of 16 bits

cbuffer Run : register(b1) {
  uint record;     // in `work`, bytes: where the mesh stands and how fine it is wanted
  uint patchesAt;  // in `mesh`, bytes: its patches (their indices are at its start)
  uint patches;    // how many of them to look at
  uint to;         // the draw's place in `indices`, bytes
  uint argsAt;     // and its arguments
};
ByteAddressBuffer mesh : register(t0);
ByteAddressBuffer work : register(t1);
RWByteAddressBuffer indices : register(u0);
RWByteAddressBuffer args : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= patches) return;
  const float4 row0 = asfloat(work.Load4(record)), row1 = asfloat(work.Load4(record + 16)), row2 = asfloat(work.Load4(record + 32));
  const float2 how = asfloat(work.Load2(record + 48));  // core/patches.h PatchView's scale; how much bigger the mesh is drawn
  const bool map = work.Load(record + 56) != 0;        // as a shadow map sees it
  const uint patch0 = patchesAt + id.x * kPatchBytes;

  // Fine enough, and the coarser ones not (both the same way to the bit: see
  // cull_patches_cs).
  const float4 balls[2] = {asfloat(mesh.Load4(patch0)), asfloat(mesh.Load4(patch0 + 16))};
  const float2 errors = asfloat(mesh.Load2(patch0 + 64));
  precise float off[2];
  [unroll] for (int i = 0; i < 2; i++) {
    precise const float4 q = float4(balls[i].xyz, 1.0);
    precise const float3 c = float3(dot(row0, q), dot(row1, q), dot(row2, q));
    precise const float d = map ? 1.0 : max(distance(c, eye.xyz) - balls[i].w * how.y, 0.1);
    off[i] = errors[i] * how.y * how.x / d;
  }
  if (off[0] > 1.0 || off[1] <= 1.0) return;

  const float4 ball = asfloat(mesh.Load4(patch0 + 32));
  const float4 q = float4(ball.xyz, 1.0);
  const float3 c = float3(dot(row0, q), dot(row1, q), dot(row2, q));
  const float r = ball.w * how.y;
  if (!ballKept(c, r + swayPad(c, r))) return;

  uint n;
  args.InterlockedAdd(argsAt, 192, n);
  const uint from = id.x * kIndexBytes, out0 = to + n * 2;
  [loop] for (uint k = 0; k < kIndexBytes; k += 16) indices.Store4(out0 + k, mesh.Load4(from + k));
}

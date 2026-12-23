// The models in patches (core/patches.h: the scanned boulders), after
// Unreal's Nanite: for each instance, of its model's patches at every level
// of detail, those that are only just fine enough for where the camera is,
// that this pass can see and that face it. Their indices are copied into the
// instance's own draw, and the draw counts them. The CPU's twin of the
// choice: core/patches.cpp patchDrawn.
//
// A group takes one run of up to 64 patches of one instance (a slice), a
// thread a patch.
#include "cull.hlsli"

static const uint kStride = 36;       // renderer.cpp kVertexBytes
static const uint kPatchBytes = 80;   // core/patches.h Patch
static const uint kIndexBytes = 384;  // 192 indices of 16 bits

cbuffer Run : register(b1) {
  uint slices;     // where this dispatch's slices start in `work`, bytes
  uint patchesAt;  // in the mesh's buffer, bytes: its patches,
  uint indexAt;    // and their indices
};
ByteAddressBuffer mesh : register(t0);
ByteAddressBuffer work : register(t1);  // slices: the instance's record, first patch, count; records: see main
ByteAddressBuffer instances : register(t3);
RWByteAddressBuffer indices : register(u0);
RWByteAddressBuffer args : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 id : SV_GroupThreadID) {
  const uint4 slice = work.Load4(slices + group.x * 16);
  if (id.x >= slice.z) return;
  const uint4 record = work.Load4(slice.x);          // the instance (bytes); its place in `indices`; its draw's arguments; as a shadow map sees it or not
  const float scale = asfloat(work.Load(slice.x + 16));  // core/patches.h PatchView
  const uint patch0 = patchesAt + (slice.y + id.x) * kPatchBytes;

  const uint4 a = instances.Load4(record.x);
  const float3 shape = asfloat(instances.Load3(record.x + 16));
  const uint axis = instances.Load(record.x + 32);
  const float3 at = asfloat(a.xyz);
  const float size = shape.y * standing(a.w, length(eye.xz - at.xz));
  if (size <= 0.0) return;

  // Fine enough, and the coarser ones not (patchError, both the same way to
  // the bit: a patch's `coarser` is another's `self`, and one must go as the
  // other comes, or there is a hole).
  const float4 balls[2] = {asfloat(mesh.Load4(patch0)), asfloat(mesh.Load4(patch0 + 16))};
  const float2 errors = asfloat(mesh.Load2(patch0 + 64));
  precise float off[2];
  [unroll] for (int i = 0; i < 2; i++) {
    precise const float3 c = placed(balls[i].xyz * size, shape, axis, at);
    precise const float d = record.w ? 1.0 : max(distance(c, eye.xyz) - balls[i].w * size, 0.1);
    off[i] = errors[i] * size * scale / d;
  }
  if (off[0] > 1.0 || off[1] <= 1.0) return;

  const float4 ball = asfloat(mesh.Load4(patch0 + 32));
  const float r = ball.w * size;
  const float3 c = placed(ball.xyz * size, shape, axis, at);
  if (!ballKept(c, r)) return;
  // All of it turned away (meshoptimizer's cone). Not in the shadow maps:
  // there the far side keeps light from leaking under a stone.
  if (!record.w) {
    const float4 cone = asfloat(mesh.Load4(patch0 + 48));
    const float3 to = c - eye.xyz;
    if (dot(to, placed(cone.xyz, shape, axis, 0.0)) >= cone.w * length(to) + r) return;
  }

  uint n;
  args.InterlockedAdd(record.z, 192, n);
  const uint from = indexAt + (slice.y + id.x) * kIndexBytes, out0 = record.y + n * 2;
  [loop] for (uint k = 0; k < kIndexBytes; k += 16) indices.Store4(out0 + k, mesh.Load4(from + k));
}

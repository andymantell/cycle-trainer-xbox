// The instanced models (core/detail.h: litter, plants, stones, trees), one by
// one: each instance that this pass can see, in this level of detail and
// still standing, is copied into its draw's list, and the draw counts it. The
// CPU's lists are of whole squares of 32 m (8 m near the camera), most of
// which lie outside the picture close to the camera, where a square holds
// thousands: Spring woods, 1.5M triangles of them drawn and 13% in view.
//
// A group takes one run of up to 64 instances of one draw (a slice).
#include "cull.hlsli"

static const uint kStride = 36;  // renderer.cpp kVertexBytes

cbuffer Run : register(b1) {
  uint slices;  // where this dispatch's slices start in `work`, bytes
};
ByteAddressBuffer instances : register(t0);
ByteAddressBuffer work : register(t1);  // slices: first, count, their draw's place in here; draws: see main
RWByteAddressBuffer lists : register(u0);
RWByteAddressBuffer args : register(u1);

// world.hlsli lodIn, lodOut, for an edge measured to the instance.
float past(float edge, float band, float at) { return saturate((at / edge - 1.0) * (0.5 / band) + 0.5); }

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint3 id : SV_GroupThreadID) {
  const uint4 slice = work.Load4(slices + group.x * 16);
  if (id.x >= slice.y) return;
  const float4 ball = asfloat(work.Load4(slice.z));       // the model's, in its own space
  const uint4 where = work.Load4(slice.z + 16);           // the list's first, its draw's arguments (bytes)
  const float4 lod = asfloat(work.Load4(slice.z + 32));   // world.hlsli lodFade

  const uint from = (slice.x + id.x) * kStride;
  const uint4 a = instances.Load4(from);       // where it stands; brightness, rank, reach, whole or not
  const uint4 b = instances.Load4(from + 16);  // turn, size, lean; its material
  const uint c = instances.Load(from + 32);    // the lean's axis
  const float3 at = asfloat(a.xyz);
  const float3 shape = asfloat(b.xyz);
  const float dist = length(eye.xz - at.xz);

  // Sunk into the ground (detail.hlsli detailStand).
  float stand = 1.0;
  if ((a.w >> 24) >= 128) {
    const float reach = float((a.w >> 16) & 255) / 255.0 * 510.0 * eye.w;
    const float thin = saturate((reach - dist) / (0.35 * reach));
    stand = saturate((thin - float((a.w >> 8) & 255) / 255.0) * 6.0);
    if (stand <= 0.0) return;
  }
  // Wholly another level's here (detail.hlsli detailLodGone).
  if (lod.z > 0.0) {
    if (lod.x < 0.0 && past(-lod.x, lod.z, dist) <= 0.0) return;
    if (lod.y < 0.0 && past(-lod.y, lod.z, dist) >= 1.0) return;
  }
  // Its ball, placed (detail.hlsli detailTurn).
  const float size = shape.y * stand;
  const float r = ball.w * size;
  if (r < look.x) return;
  const float3 p = ball.xyz * size;
  const float co = cos(shape.x), si = sin(shape.x);
  float3 q = float3(co * p.x + si * p.z, p.y, -si * p.x + co * p.z);
  if (shape.z != 0.0) {
    const float3 k = float3(f16tof32(c & 0xffff), 0.0, f16tof32(c >> 16));
    const float ct = cos(shape.z), st = sin(shape.z);
    q = q * ct + cross(k, q) * st + k * (dot(k, q) * (1.0 - ct));
  }
  q += at;
  if (!ballKept(q, r + swayPad(q, r))) return;

  uint n;
  args.InterlockedAdd(where.y + 4, 1, n);
  const uint to = (where.x + n) * kStride;  // (there is room for every instance of the draw)
  lists.Store4(to, a);
  lists.Store4(to + 16, b);
  lists.Store(to + 32, c);
}

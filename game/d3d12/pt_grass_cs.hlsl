// PR 317's grass_cull_cs at 42b3ffc, for the pipeline test (pipeline_test.cpp).
// Sorts the sward's clumps (core/grass.h) before they are drawn: each one
// of a square's (a run of instances in the layout grass2_vs reads) that is
// in view and still standing is copied into the list of the level its own
// distance asks for, and that level's indirect draw counts it. The rest are
// not drawn at all. Without it a 12 m square was drawn whole, at the level
// of its nearest corner: about three quarters of the grass's triangles were
// off the side of the picture or already sunk into the ground.
//
// One dispatch a square, a clump a thread. The dispatches may overlap: they
// only add to the counts, and each writes only the places it was given.
static const uint kLevels = 7;       // core/grass.h kSwardLevels; after them the finer leaves' kFineLevels
static const uint kStride = 36;      // renderer.cpp kVertexBytes
static const uint kArgsStride = 20;  // D3D12_DRAW_INDEXED_ARGUMENTS

cbuffer Cull : register(b0) {
  float4 planes[4];  // the view's sides, facing in (xyz unit length)
  float3 eye;        // the camera, as grass2_vs has it (camPos)
  float reach;       // the leaves' reach (kGrassReach)
  uint count;        // the square's clumps
  uint3 room;        // how many clumps each of the lists holds: the full levels', the lite ones', the far one's
  float4 endsA;      // how far each level but the last goes (kSwardEnds)
  float4 endsB;
  float3 fine;       // how far each of the finer leaves' levels goes (kFineEnds; 0: none of them)
  uint fineRoom;     // how many clumps each of their lists holds
};
ByteAddressBuffer clumps : register(t0);
RWByteAddressBuffer lists : register(u0);  // the levels' lists, one after another
RWByteAddressBuffer args : register(u1);   // the levels' draws

// Puts the clump in a list, and counts it.
void put(uint level, uint first, uint holds, uint4 a, uint4 b, uint c) {
  uint k;
  args.InterlockedAdd(level * kArgsStride + 4, 1, k);
  if (k >= holds) {  // (full: not expected, there is room for all that can be in view)
    uint was;
    args.InterlockedMin(level * kArgsStride + 4, holds, was);
    return;
  }
  const uint to = (first + k) * kStride;
  lists.Store4(to, a);
  lists.Store4(to + 16, b);
  lists.Store(to + 32, c);
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= count) return;
  const uint from = id.x * kStride;
  const uint4 a = clumps.Load4(from);  // where it stands; its colour, the rank in the top byte
  const float3 at = asfloat(a.xyz);
  const float rank = float(a.w >> 24) / 255.0;

  // Sunk into the ground (grass2_vs: thin, stand).
  const float dist = length(eye.xz - at.xz);
  const float thin = saturate((reach - dist) / max(reach - 22.0, 1.0));
  if (thin <= rank) return;

  // Out of view: a ball round all it can fill, its stems (up to 1.6 times
  // the leaves' height) laid any way by the wind and the bike.
  const uint4 b = clumps.Load4(from + 16);  // turn, height, width; its material
  const float height = asfloat(b.y), width = asfloat(b.z);
  const float4 mid = float4(at.x, at.y + 0.7 * height, at.z, 1.0);
  const float ball = 0.55 * width + 1.7 * height + 0.15;
  for (int p = 0; p < 4; p++)
    if (dot(planes[p], mid) < -ball) return;

  uint level = 0;
  level += dist >= endsA.x ? 1 : 0;
  level += dist >= endsA.y ? 1 : 0;
  level += dist >= endsA.z ? 1 : 0;
  level += dist >= endsA.w ? 1 : 0;
  level += dist >= endsB.x ? 1 : 0;
  level += dist >= endsB.y ? 1 : 0;

  const uint holds = level < 3 ? room.x : level < 6 ? room.y : room.z;
  const uint first = min(level, 3) * room.x + (level > 3 ? level - 3 : 0) * room.y;
  const uint c = clumps.Load(from + 32);
  put(level, first, holds, a, b, c);

  // Close by, its finer leaves too.
  if (dist < fine.z) {
    const uint f = (dist >= fine.x ? 1 : 0) + (dist >= fine.y ? 1 : 0);
    put(kLevels + f, 3 * room.x + 3 * room.y + room.z + f * fineRoom, fineRoom, a, b, c);
  }
}

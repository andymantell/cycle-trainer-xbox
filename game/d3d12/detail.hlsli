// Incidental detail (core/detail.h): a model drawn once per instance, the
// same placement in the lit pass (detail_vs) and the shadow maps
// (detail_depth_vs). Two vertex streams: the model's own vertices in the
// world's layout, and per instance (core/detail.cpp packDetail):
//   at     where its origin stands, on the land
//   shape  x its turn (radians), y its size, z its lean (radians)
//   tint   r its brightness / 2; g its rank (the order they thin out in);
//          b its reach / 510 m (core/detail.h kDetailMaxReach); a 0 for a piece
//          drawn whole (a tree), else 1
//   axis   the lean's level axis, x and z
#include "world.hlsli"

struct DIn {
  float3 pos : POSITION;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  uint4 mat : MATERIAL;
  float2 uv : TEXCOORD;
  float3 at : POSITION1;
  float4 tint : COLOR1;
  float3 shape : NORMAL1;
  uint4 imat : MATERIAL1;
  float2 axis : TEXCOORD1;
};

// How much of its size an instance keeps at this distance from the camera:
// all of it out to about two thirds of its reach, then they shrink into
// the ground by rank, the last gone by the reach itself. drawPad: every
// reach times this (--detail-reach).
float detailStand(DIn v) {
  if (v.tint.a < 0.5) return 1.0;  // (a tree: whole, till its impostor takes over)
  float reach = v.tint.b * 510.0 * drawPad;
  float dist = length(camPos.xz - v.at.xz);
  float thin = saturate((reach - dist) / (0.35 * reach));
  // (Rank scaled to 5/6 so that each one, up to rank 1, is whole once the
  // camera is close enough (thin 1), and sinks over a sixth of thin's span.
  // Unscaled, ranks over 5/6 never reached full size and those near 1 were
  // never seen at all, however close: a sixth of the ground's detail.)
  return saturate((thin - v.tint.g * (5.0 / 6.0)) * 6.0);
}

// An instance's distance from the camera across the ground: what its own
// levels cross-fade by (world.hlsli lodCut, lodFade's negative edges;
// core/detail.cpp measures the squares the same way).
float detailLodAt(DIn v) { return length(camPos.xz - v.at.xz); }
// Whether this level of it is wholly the other's here (lodFade): then it
// is folded away to a point before any pixel of it is shaded. (Measured
// to its origin, so only the instances in the band are drawn twice.)
bool detailLodGone(DIn v) {
  bool gone = false;
  [branch] if (lodFade.z > 0.0) {
    const float at = detailLodAt(v);
    gone = (lodFade.x < 0.0 && lodIn(0.0, at) <= 0.0) || (lodFade.y < 0.0 && lodOut(0.0, at) >= 1.0);
  }
  return gone;
}

// Turned (raymath MatrixRotateY, after scaling), then leant about the axis
// (MatrixRotate: Rodrigues), as core/detail.cpp detailPoint.
float3 detailTurn(float3 p, DIn v) {
  float c = cos(v.shape.x), s = sin(v.shape.x);
  float3 r = float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
  if (v.shape.z != 0.0) {
    float3 k = float3(v.axis.x, 0.0, v.axis.y);
    float ct = cos(v.shape.z), st = sin(v.shape.z);
    r = r * ct + cross(k, r) * st + k * (dot(k, r) * (1.0 - ct));
  }
  return r;
}

// How far a clump of leaf close to the camera has swung about the point it
// hangs from (core/leaf_sprays.cpp: mat.y a corner's distance from there in
// half centimetres, mat.z the clump's own time), out of its plane: each its
// own slow and quick turn, together about a tenth of a radian in a fresh
// breeze, wilder in the gusts. 0 for all else.
float3 leafFlutter(DIn v, float t) {
  float3 off = float3(0, 0, 0);
  [branch] if (windSpot.w > 1.5 && v.mat.y > 0 && v.mat.x >= kPlantMaterial) {
    const float own = float(v.mat.z) * (6.2832 / 255.0), k = min(windOver(v.at.xz, t) / 6.5, 1.6);  // (how far that can be: core/leaf_sprays.h kFlutterMost)
    const float turn = k * (0.075 * sin(t * 6.1 + own) + 0.055 * sin(t * 10.7 + own * 3.0) + 0.05 * k);
    off = detailTurn(v.nrm, v) * (turn * float(v.mat.y) * 0.005 * v.shape.y);
  }
  return off;
}

// Where a vertex lands in the world at time t (swaying as the soup's
// plants do: world.hlsli swayedAt, with the instance already placed).
float4 detailWorld(DIn v, float stand, float t) {
  float3 p = v.at + detailTurn(v.pos * (v.shape.y * stand), v) + leafFlutter(v, t) * stand;
  float4x4 id = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
  return swayedAt(p, v.col.a, id, t, swayLee(p, v.col.a, id));
}

// Its clip position, as the lit pass (detail_vs) and the depth pre-pass
// (detail_prepass_vs) both take it: the same maths, precise, so their
// depths match to the bit and the lit pass can test them for equality.
float4 detailClip(DIn v, float stand, out float4 world) {
  world = detailWorld(v, stand, time);
  precise float4 pos = mul(viewProj, world);
  pos.xy += jitter * pos.w;
  return pos;
}

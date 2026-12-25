// Leaving out what a pass can't see, piece by piece (core/geo_cull.h, whose
// ballKept this is the twin of): what cull_instances_cs and cull_clusters_cs
// share.
cbuffer Cull : register(b0) {  // core/geo_cull.h CullView
  float4 side[4];
  float4 seen[5];
  float4 sun;
  float4 eye;
  float4 look;
  float4 clipOf[3];
  float4 zOf;
};
Texture2D<float> pyramid : register(t2);  // pyramid_cs

static const int2 kPyramidAt[5] = {int2(0, 0), int2(512, 0), int2(512, 128), int2(640, 128), int2(704, 128)};

// Behind the furthest depth of every cell it covers (geo_cull.cpp ballHidden).
bool ballHidden(float3 c, float r) {
  float2 lo = 1e9, hi = -1e9;
  float near0 = 1e9;
  [unroll] for (int k = 0; k < 8; k++) {
    const float4 q = float4(c + r * float3(k & 1 ? 1.0 : -1.0, k & 2 ? 1.0 : -1.0, k & 4 ? 1.0 : -1.0), 1.0);
    const float w = dot(clipOf[2], q);
    near0 = min(near0, w);
    const float2 at = float2(dot(clipOf[0], q), -dot(clipOf[1], q)) / max(w, 0.1) * 0.5 + 0.5;
    lo = min(lo, at), hi = max(hi, at);
  }
  if (near0 < 0.2) return false;
  const float2 cells = float2(512, 256);
  lo = max(lo * cells - 1.0, 0.0), hi = min(hi * cells + 1.0, cells - 0.5);
  const float size = max(hi.x - lo.x, hi.y - lo.y);
  int l = 0;
  [unroll] for (int i = 0; i < 5; i++) l += size > float(3 << i) ? 1 : 0;
  if (l >= 5) return false;
  const int2 from = int2(lo) >> l, to = int2(hi) >> l;
  float far0 = 0.0;
  [loop] for (int y = from.y; y <= to.y; y++)
    [loop] for (int x = from.x; x <= to.x; x++) far0 = max(far0, pyramid.Load(int3(kPyramidAt[l] + int2(x, y), 0)));
  return zOf.x + zOf.y / (near0 * 0.999) > far0;
}

bool ballKept(float3 c, float r) {
  const float4 at = float4(c, 1.0);
  // (The least of the four at once, rather than a test and a branch each.)
  const float in4 = min(min(dot(side[0], at), dot(side[1], at)), min(dot(side[2], at), dot(side[3], at)));
  if (in4 < -r) return false;
  [branch] if (sun.w > 0.0) {
    float least = 1e9;
    [unroll] for (int i = 0; i < 5; i++)
      least = min(least, dot(seen[i], at) + max(0.0, -dot(seen[i].xyz, sun.xyz) * sun.w));
    if (least < -r) return false;
  }
  [branch] if (look.w > 0.0) return !ballHidden(c, r);
  return true;
}

// An instanced model's point (scaled by `size` already), turned, leant and
// set down (detail.hlsli detailTurn): shape: its turn, size and lean; axis:
// the lean's, two halves. at 0: a direction.
float3 placed(float3 p, float3 shape, uint axis, float3 at) {
  const float co = cos(shape.x), si = sin(shape.x);
  float3 q = float3(co * p.x + si * p.z, p.y, -si * p.x + co * p.z);
  if (shape.z != 0.0) {
    const float3 k = float3(f16tof32(axis & 0xffff), 0.0, f16tof32(axis >> 16));
    const float ct = cos(shape.z), st = sin(shape.z);
    q = q * ct + cross(k, q) * st + k * (dot(k, q) * (1.0 - ct));
  }
  return q + at;
}

// How much of its size an instance keeps, dist from the camera across the
// ground (detail.hlsli detailStand); tint: its colour's bytes.
float standing(uint tint, float dist) {
  if ((tint >> 24) < 128) return 1.0;
  const float reach = float((tint >> 16) & 255) / 255.0 * 510.0 * eye.w;
  const float thin = saturate((reach - dist) / (0.35 * reach));
  return saturate((thin - float((tint >> 8) & 255) / 255.0 * (5.0 / 6.0)) * 6.0);  // (as detailStand)
}

// How far the wind, and near the camera the bike, may move something from
// where it was built (world.hlsli swayedAt); and near it the trees' leaves,
// turning on their twigs as far out as core/detail.h kTreeSpray, 25 m across
// the ground (detail.hlsli leafFlutter), so a little further on a slope.
float swayPad(float3 c, float r) { return length(c - eye.xyz) < r + 32.0 ? look.z : look.y; }

static const uint kArgsStride = 20;  // D3D12_DRAW_INDEXED_ARGUMENTS

// Leaving out what a pass can't see, piece by piece (core/geo_cull.h, whose
// ballKept this is the twin of): what cull_instances_cs and cull_clusters_cs
// share.
cbuffer Cull : register(b0) {  // core/geo_cull.h CullView
  float4 side[4];
  float4 seen[5];
  float4 sun;
  float4 eye;
  float4 look;
};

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
  return true;
}

// How far the wind, and near the camera the bike, may move something from
// where it was built (world.hlsli swayedAt).
float swayPad(float3 c, float r) { return length(c - eye.xyz) < r + 25.0 ? look.z : look.y; }

static const uint kArgsStride = 20;  // D3D12_DRAW_INDEXED_ARGUMENTS

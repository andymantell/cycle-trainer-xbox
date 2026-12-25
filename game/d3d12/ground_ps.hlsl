// The land from straight above into the kept ground (ground_cache.hlsli):
// world_ps's own steps for what the land is made of, with no light on it.
#define GROUND_PASS 1
#include "world_ps.hlsl"

struct GroundOut {
  float4 col : SV_Target0;
  float4 bump : SV_Target1;
  float2 over : SV_Target2;
};

GroundOut main(VOut i) {
  // (Only what world_ps looks up there; the rest is left empty, and drawn there as ever.)
  if (i.mat == 0 || i.mat >= kPlantMaterial || i.uv.x < 1.5) discard;
  Grads g;
  // (The photos a little finer than a texel: the lit pass reads these maps
  // through a filter of its own, and twice filtered the ground went soft.)
  g.dx = ddx(i.world) * 0.7, g.dy = ddy(i.world) * 0.7;
  // (As main has it: the land's own normal, or its triangle's.)
  float3 n;
  if (smoothShade > 0.5 || dot(i.nrm, i.nrm) > 0.25) {
    n = normalize(i.nrm);
  } else {
    n = normalize(cross(g.dx, g.dy));
    if (n.y < 0.0) n = -n;
  }
  const float3 geomN = n;
  // (How far off this map is looked at from, for what changes with distance.)
  const float dist = groundAt.y;
  float3 albedo = toLinear(i.col.rgb);
  float bare = 0.0, groove = 0.0, crease = 0.0, floorK;
  [branch] if (i.uv.x > kTrailU - 8.0) trailSkin(i, dist, albedo, n, bare, groove, crease);
  Surface s;
  s.albedo = 0.0, s.n = 0.0, s.rough = 0.0, s.ao = 0.0, s.height = 0.0;
  float all = 0.0;
  [loop] for (int part = 0; part < 3; part++) {
    float share;
    const Surface t = landSkin(i, g, n, geomN, albedo, dist, bare, 0.0, part, floorK, share);
    [flatten] if (share > 0.01) {
      s.albedo += t.albedo * share, s.n += t.n * share, s.rough += t.rough * share;
      s.ao += t.ao * share, s.height += t.height * share, all += share;
    }
  }
  all = max(all, 0.01);
  s.albedo /= all, s.rough /= all, s.ao /= all, s.height /= all;
  s.n = normalize(s.n);
  landMarks(s, i, g, geomN, groove, crease);
  GroundOut o;
  o.col = float4(s.albedo, lerp(kGroundAo, 1.0, saturate(s.ao)));
  o.bump = float4(s.n.xz * (127.0 / 255.0) + 127.0 / 255.0, s.rough, s.height);
  o.over = float2(bare, 1.0 - (1.0 - bare) * (1.0 - floorK));
  return o;
}

// (With temporal upscaling off, --upscale old; upscale_cs otherwise.)
// The scene resolved for everything after it, in one compute pass: the
// ambient occlusion taken off (what ao_apply_ps did, as a blend into the
// scene), then temporal antialiasing (what taa_ps did, into the history,
// then copied back over the scene). Merged, the occlusion is worked out
// once per texel into a tile shared by the group, which the antialiasing's
// 3 x 3 neighbourhoods read; and nothing full size is written but the new
// history, which the bloom, the blur and the composite read.
//
// Occlusion: the part of each pixel's light that came from the sky and the
// ground's bounce (the world wrote it to the aux target, world_ps), times
// how much of it is shut out. The half-size occlusion (ao_blur_cs) is
// brought up to full size from its four nearest texels, weighted by
// nearness and by distance, so edges stay sharp.
//
// Antialiasing: each frame is drawn a sub-pixel off from the last
// (world_vs's jitter, a Halton (2, 3) sequence), and this blends it into
// the history of earlier frames, so edges, thin things and fine texture
// settle over a few frames instead of crawling. The history is fetched
// where each pixel was last frame (the world's motion target, taken from
// whichever of the 3 x 3 round it is nearest the camera, so edges carry
// their own motion), with a Catmull-Rom filter so it stays sharp. Whatever
// it says is clipped towards the box of colours round the pixel this frame
// (variance clipping in YCoCg, after Salvi 2016), so what has moved or
// newly come into view doesn't ghost. All of that in a compressed space
// (Karis 2014: c / (1 + max(c))) so a few very bright pixels don't
// dominate.
//
// t0: the scene; t1: last frame's history; t2: motion (uv per frame);
// t3: aux (ambient light, distance in alpha); t4: the smoothed occlusion.
// a: texel (xy), this frame's weight, 1: no history (the scene as it is).
// b: x the occlusion's strength (a power on visibility; 0: none, the
// occlusion not worked out), y 1: add the light shafts (t5, half size:
// shafts_ps), plus 2: the volumetric fog under them (t8: froxel_cs's sums), zw
// the occlusion's size.
// c: x 1: the bounced light (gi_cs, quarter size: t6 smoothed, t7 its
// distances), y the volumetric fog's reach (m), zw its size. It scales the same ambient light: what's left
// of it is the share of the sky still seen (the lower of the occlusion's
// and the bounce's own visibility) plus the bounce, as a share of it.
// u0: this frame's history, and in alpha the pixel's distance from the
// camera (for the rain over it in the composite, which runs while the
// next frame overwrites the aux target).
#include "resolve.hlsli"
RWTexture2D<float4> out0 : register(u0);

// The group's 8 x 8 pixels and a ring of one round them: squashed colour
// (occlusion off) and distance.
#define TILE (GROUP + 2)
groupshared float4 tile[TILE * TILE];

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  int2 size = int2(1.0 / a.xy + 0.5);
  int2 last = size - 1;
  int2 corner = int2(gid.xy) * GROUP - 1;
  for (uint k = gi; k < TILE * TILE; k += GROUP * GROUP) {
    int2 q = clamp(corner + int2(k % TILE, k / TILE), int2(0, 0), last);
    tile[k] = litAt(q, a.xy);
  }
  GroupMemoryBarrierWithGroupSync();
  int2 p = int2(id.xy);
  if (any(p > last)) return;
  int2 at = int2(id.xy) - corner;  // in the tile
  float3 now = tile[at.y * TILE + at.x].rgb;
  const float dist = tile[at.y * TILE + at.x].a;
  if (a.w > 0.5) {
    out0[p] = float4(unsquash(now), dist);
    return;
  }
  float3 m1 = 0, m2 = 0;
  float nearest = 1e9;
  int2 nearestAt = p;
  [unroll] for (int y = -1; y <= 1; y++) {
    [unroll] for (int x = -1; x <= 1; x++) {
      float4 t = tile[(at.y + y) * TILE + at.x + x];
      float3 v = toYCoCg(t.rgb);
      m1 += v;
      m2 += v * v;
      if (t.a < nearest) {
        nearest = t.a;
        nearestAt = clamp(p + int2(x, y), int2(0, 0), last);
      }
    }
  }
  float3 mean = m1 / 9.0;
  float3 sigma = sqrt(abs(m2 / 9.0 - mean * mean)) * 1.25;
  float2 uv = (float2(p) + 0.5) * a.xy;
  float2 prevUv = uv - tex2.Load(int3(nearestAt, 0)).rg;
  if (any(prevUv < 0.0) || any(prevUv > 1.0)) {
    out0[p] = float4(unsquash(now), dist);
    return;
  }
  float3 h = toYCoCg(squash(history(prevUv)));
  // Clip the history towards the middle of the box until it's inside.
  float3 ext = sigma + 1e-5;
  float3 off = h - mean;
  float3 unit = abs(off / ext);
  float out_ = max(unit.x, max(unit.y, unit.z));
  if (out_ > 1.0) h = mean + off / out_;
  float3 blended = lerp(fromYCoCg(h), now, a.z);
  out0[p] = float4(unsquash(blended), dist);
}

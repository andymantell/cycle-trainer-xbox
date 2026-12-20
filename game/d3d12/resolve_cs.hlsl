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
#include "post_cs.hlsli"
#include "froxel.hlsli"
RWTexture2D<float4> out0 : register(u0);
Texture2D tex8 : register(t8);  // the volumetric fog's sums (froxel_cs)

float3 squash(float3 v) { return v / (1.0 + max(max(v.r, v.g), v.b)); }
float3 unsquash(float3 v) { return v / max(1.0 - max(max(v.r, v.g), v.b), 1e-4); }
float3 toYCoCg(float3 v) {
  return float3(dot(v, float3(0.25, 0.5, 0.25)), dot(v, float3(0.5, 0.0, -0.5)), dot(v, float3(-0.25, 0.5, -0.25)));
}
float3 fromYCoCg(float3 v) { return float3(v.x + v.y - v.z, v.x + v.z, v.x - v.y - v.z); }

// The bounced light at full-size pixel p (distance dist): the quarter-size
// texels round it, weighted by nearness and by distance.
float4 bounced(int2 p, float dist) {
  float2 hp = (float2(p) + 0.5) * 0.25 - 0.5;
  int2 base = int2(floor(hp));
  float2 fr = hp - float2(base);
  int2 last = int2(c.zw) - 1;
  float4 sum = 0.0;
  float wsum = 0.0;
  [unroll] for (int y = 0; y <= 1; y++) {
    [unroll] for (int x = 0; x <= 1; x++) {
      int2 at = clamp(base + int2(x, y), int2(0, 0), last);
      float g = tex7.Load(int3(at, 0)).r;
      float close = (x == 1 ? fr.x : 1.0 - fr.x) * (y == 1 ? fr.y : 1.0 - fr.y) + 1e-3;
      float w = close / (1e-3 + abs(g - dist) / max(dist, 1.0));
      sum += tex6.Load(int3(at, 0)) * w;
      wsum += w;
    }
  }
  return sum / wsum;
}

// The occlusion at full-size pixel p (distance dist), from the half-size
// texels round it.
float nearVisibility(int2 p, float dist) {
  float2 hp = (float2(p) + 0.5) * 0.5 - 0.5;
  int2 base = int2(floor(hp));
  float2 fr = hp - float2(base);
  int2 last = int2(b.zw) - 1;
  float sum = 0.0, wsum = 0.0;
  [unroll] for (int y = 0; y <= 1; y++) {
    [unroll] for (int x = 0; x <= 1; x++) {
      float2 o = tex4.Load(int3(clamp(base + int2(x, y), int2(0, 0), last), 0)).rg;
      float close = (x == 1 ? fr.x : 1.0 - fr.x) * (y == 1 ? fr.y : 1.0 - fr.y) + 1e-3;
      float w = close / (1e-3 + abs(o.g - dist) / max(dist, 1.0));
      sum += o.r * w;
      wsum += w;
    }
  }
  return sum / wsum;
}

// The scene at p with the occlusion taken off; dist: the aux target's distance.
float3 occluded(int2 p, out float dist) {
  float4 aux = tex3.Load(int3(p, 0));
  float3 s = tex0.Load(int3(p, 0)).rgb;
  dist = aux.a;
  if ((b.x <= 0.0 && c.x < 0.5) || dot(aux.rgb, float3(1, 1, 1)) <= 0.0) return s;
  float keep = 1.0;
  [branch] if (b.x > 0.0) keep = pow(saturate(nearVisibility(p, aux.a)), b.x);
  [branch] if (c.x > 0.5) {
    float4 g = bounced(p, aux.a);
    keep = min(keep, g.a) + g.rgb;
  }
  return s - aux.rgb * (1.0 - keep);
}

// The history at uv, Catmull-Rom from 5 bilinear taps (the corners dropped).
float3 history(float2 uv) {
  float2 size = 1.0 / a.xy;
  float2 pos = uv * size;
  float2 t1 = floor(pos - 0.5) + 0.5;
  float2 fr = pos - t1;
  float2 w0 = fr * (-0.5 + fr * (1.0 - 0.5 * fr));
  float2 w1 = 1.0 + fr * fr * (-2.5 + 1.5 * fr);
  float2 w2 = fr * (0.5 + fr * (2.0 - 1.5 * fr));
  float2 w3 = fr * fr * (-0.5 + 0.5 * fr);
  float2 w12 = w1 + w2;
  float2 t0 = (t1 - 1.0) * a.xy, t3 = (t1 + 2.0) * a.xy, t12 = (t1 + w2 / w12) * a.xy;
  float wa = w12.x * w0.y, wb = w0.x * w12.y, wc = w12.x * w12.y, wd = w3.x * w12.y, we = w12.x * w3.y;
  float3 s = tex1.SampleLevel(linearClamp, float2(t12.x, t0.y), 0).rgb * wa +
             tex1.SampleLevel(linearClamp, float2(t0.x, t12.y), 0).rgb * wb +
             tex1.SampleLevel(linearClamp, t12, 0).rgb * wc +
             tex1.SampleLevel(linearClamp, float2(t3.x, t12.y), 0).rgb * wd +
             tex1.SampleLevel(linearClamp, float2(t12.x, t3.y), 0).rgb * we;
  return max(s / (wa + wb + wc + wd + we), 0.0);
}

// The volumetric fog's sums (froxel_cs, t8, when b.y has 2) at screen uv
// and distance dist: between the two slices either side, each read with
// the hardware's filter across the screen (kept inside its own slice).
float4 froxelAt(float2 uv, float dist) {
  const float reach = c.y;
  const float s = froxSlice(min(dist, reach), reach);  // (the sky: the whole reach)
  const float2 xy = clamp(uv * float2(kFroxW, kFroxH), 0.5, float2(kFroxW, kFroxH) - 0.5);
  const float2 tex = 1.0 / float2(kFroxW, kFroxH * kFroxD);
  // (Slice k holds the sums to its far side, slice coordinate k + 1.)
  const float t = s - 1.0;
  const int k0 = int(floor(t));
  const float f = t - float(k0);
  float4 v0 = float4(0.0, 0.0, 0.0, 1.0);
  if (k0 >= 0) v0 = tex8.SampleLevel(linearClamp, (xy + float2(0.0, float(k0 * kFroxH))) * tex, 0);
  const float4 v1 = tex8.SampleLevel(linearClamp, (xy + float2(0.0, float(min(k0 + 1, kFroxD - 1) * kFroxH))) * tex, 0);
  return lerp(v0, v1, f);
}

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
    float dist;
    float3 lit = occluded(q, dist);
    if (b.y > 1.5) {
      // The volumetric fog (froxel_cs): the air between the camera and
      // this pixel, at its distance in the grid.
      const float4 fog = froxelAt((float2(q) + 0.5) * a.xy, dist);
      lit = lit * fog.a + fog.rgb;
    }
    // (The beams on top: per pixel, so fine ones through the branches
    // show; in the grid they came out a smooth glow, Xbox 82af736.)
    if (fmod(b.y, 2.0) > 0.5) lit += tex5.SampleLevel(linearClamp, (float2(q) + 0.5) * a.xy, 0).rgb;
    tile[k] = float4(squash(clamp(lit, 0.0, 65000.0)), dist);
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

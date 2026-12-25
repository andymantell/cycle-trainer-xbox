// The resolve (resolve_cs: the occlusion, the bounced light, the fog and
// temporal antialiasing in one pass), building the picture at the output's
// size from a smaller 3D picture: temporal upscaling. Each frame is drawn
// a different fraction of a pixel off (world_vs's jitter), so over a few
// frames the small picture's samples land all over the output's pixels, and
// a history kept at the output's size gathers detail no one frame has.
//
// For each output pixel: this frame's samples round it, weighted by how
// near each really fell (its pixel's centre less the jitter) in output
// pixels; how much of them goes into the history follows how near the best
// one was, so a pixel nothing landed on this frame keeps what it has. The
// history is fetched and clipped as resolve_cs does, with two changes: what
// holds still on the screen keeps a longer memory and a looser clip
// (finer, steadier detail), and what moves takes more of the new frame,
// since every refetch at a fraction of a pixel softens the history a
// little. The sky, which writes no motion, follows the camera's turn.
//
// A change of the 3D picture's size leaves the history alone: a step of
// the dynamic resolution no longer starts it afresh.
//
// t0..t8, u0: as resolve_cs (t1 and u0 at the output's size).
// a: the output's texel (xy), the new frame's weight where still, 1: no
// history. b, c: as resolve_cs.
// d: the 3D picture's size (xy), this frame's jitter in its pixels (zw).
// e: the weight where moving, the clip's width where still and moving (in
// standard deviations), the weight's floor while the history is young.
// f, xa, xb, xc: rows of the camera's reprojection (mblur_cs), for the sky.
#include "resolve.hlsli"
RWTexture2D<float4> out0 : register(u0);

static const float kSkyFrom = 60000.0;  // (renderer.cpp kFarAux is 65000)
static const float kNarrow = 2.29;      // how fast a sample's weight falls off, per output pixel squared
static const float kBoxFall = 0.5;      // and its say in the clip's box, per 3D pixel squared

// The group's output pixels read at most this many 3D pixels across: its
// own 16, times how much bigger the 3D picture may be than the output
// (core/stage_demo.h kMostRes, 1.3), and a ring of one round them.
#define UPGROUP 16
#define UPTILE (UPGROUP + 8)
groupshared float4 tile[UPTILE * UPTILE];

[numthreads(UPGROUP, UPGROUP, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  const int2 size = int2(d.xy + 0.5), last = size - 1;
  const float2 ratio = d.xy * a.xy;  // 3D pixels per output pixel (mostly 1 or less)
  // The 3D pixels this group reads, from corner on, across * down.
  const int2 corner = int2(floor((float2(gid.xy) * UPGROUP + 0.5) * ratio)) - 1;
  const int2 far = int2(floor((float2(gid.xy) * UPGROUP + UPGROUP - 0.5) * ratio)) + 1;
  const uint across = uint(min(far.x - corner.x + 1, UPTILE)), down = uint(min(far.y - corner.y + 1, UPTILE));
  for (uint k = gi; k < across * down; k += UPGROUP * UPGROUP) {
    const int2 q = clamp(corner + int2(k % across, k / across), int2(0, 0), last);
    tile[k] = litAt(q, 1.0 / d.xy);
  }
  GroupMemoryBarrierWithGroupSync();
  const float2 uv = (float2(id.xy) + 0.5) * a.xy;
  if (any(uv > 1.0)) return;
  const float2 at = uv * d.xy;          // this pixel in the 3D picture
  const int2 mid = int2(floor(at));     // and the 3D pixel it's in
  const int2 t0 = mid - corner;
  // The 3 x 3's weights, apart in x and y: how far each sample fell.
  const float3 dx = float3(-1.0, 0.0, 1.0) + (float(mid.x) + 0.5 - d.z - at.x);
  const float3 dy = float3(-1.0, 0.0, 1.0) + (float(mid.y) + 0.5 - d.w - at.y);
  const float3 nx = exp(-kNarrow / (ratio.x * ratio.x) * dx * dx), ny = exp(-kNarrow / (ratio.y * ratio.y) * dy * dy);
  const float3 bx = exp(-kBoxFall * dx * dx), by = exp(-kBoxFall * dy * dy);
  float3 sum = 0, m1 = 0, m2 = 0;
  float wsum = 0, wbox = 0, best = 0;
  float nearest = 1e9;
  int2 nearestAt = mid;
  [unroll] for (int y = 0; y < 3; y++) {
    [unroll] for (int x = 0; x < 3; x++) {
      const float4 t = tile[(t0.y + y - 1) * int(across) + t0.x + x - 1];
      const float3 v = toYCoCg(t.rgb);
      const float w = nx[x] * ny[y], wb = bx[x] * by[y];
      sum += v * w, wsum += w, best = max(best, w);
      m1 += v * wb, m2 += v * v * wb, wbox += wb;
      if (t.a < nearest) {
        nearest = t.a;
        nearestAt = clamp(mid + int2(x - 1, y - 1), int2(0, 0), last);
      }
    }
  }
  const float dist = tile[t0.y * int(across) + t0.x].a;
  const float3 mean = m1 / wbox;
  const float3 now = sum / max(wsum, 1e-6);
  // Where it was last frame.
  float2 motion;
  if (nearest >= kSkyFrom) {
    const float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    const float4 prev = float4(dot(f, clip), dot(xa, clip), dot(xb, clip), dot(xc, clip));
    const float2 pn = prev.xy / max(abs(prev.w), 1e-6) * (prev.w < 0.0 ? -1.0 : 1.0);
    motion = uv - float2(pn.x * 0.5 + 0.5, 0.5 - pn.y * 0.5);
  } else {
    motion = tex2.Load(int3(nearestAt, 0)).rg;
  }
  const float2 prevUv = uv - motion;
  if (a.w > 0.5 || any(prevUv < 0.0) || any(prevUv > 1.0)) {
    // (No history: the samples round it blended smoothly.)
    out0[id.xy] = float4(unsquash(max(fromYCoCg(mean), 0.0)), dist);
    return;
  }
  const float moving = saturate(length(motion / a.xy) * 2.0);
  float3 h = toYCoCg(squash(history(prevUv)));
  // Clip the history towards the middle of the box until it's inside.
  const float3 ext = sqrt(abs(m2 / wbox - mean * mean)) * lerp(e.y, e.z, moving) + 1e-5;
  const float3 off = h - mean;
  const float3 unit = abs(off / ext);
  const float out_ = max(unit.x, max(unit.y, unit.z));
  if (out_ > 1.0) h = mean + off / out_;
  const float3 blended = lerp(h, now, best * max(lerp(a.z, e.x, moving), e.w));
  out0[id.xy] = float4(unsquash(max(fromYCoCg(blended), 0.0)), dist);
}

// The volumetric fog, second half: each column of the view's grid
// (froxel.hlsli) summed from the camera out, cell by cell: the light the
// air scatters towards the eye so far, and how much of what lies behind
// still gets through. resolve_cs reads it at each pixel's distance:
// colour * through + scattered.
//
// Each cell is first blended with what the same place in the air held last
// frame (its cell then, found through last frame's camera): froxel_ps reads
// each cell at one point, a different depth each frame, with one shadow
// read, so under leaves a cell flicked between sun and shade frame to frame
// (Xbox 105f5e1: pale puffs over the spring canopy). Averaged over frames,
// as the antialiasing averages the picture.
//
// t0: this frame's cells: light (rgb, per metre), the mist's density (a,
// per metre), froxel_ps; t1: last frame's blended cells.
// a: x the reach (m), y this frame's share (1: no history).
// b: the camera (xyz); c: forward; d: right * tan(half fov x); e: up *
// tan(half fov y); f: last frame's camera (xyz).
// xa..xd: last frame's view and projection, by rows.
// u0: the sums: at slice k, from the camera to the far side of cell k (rgb
// the scattered light, a what gets through). u1: this frame's blended cells.
#include "post_cs.hlsli"
#include "froxel.hlsli"
RWTexture2D<float4> out0 : register(u0);
RWTexture2D<float4> out1 : register(u1);

// Last frame's blended cells at screen uv and slice coordinate s (cell
// centres at k + 0.5), filtered across the screen and between slices.
float4 lastAt(float2 uv, float s) {
  const float2 xy = clamp(uv * float2(kFroxW, kFroxH), 0.5, float2(kFroxW, kFroxH) - 0.5);
  const float2 tex = 1.0 / float2(kFroxW, kFroxH * kFroxD);
  const float t = clamp(s - 0.5, 0.0, float(kFroxD - 1));
  const int k0 = int(floor(t));
  const int k1 = min(k0 + 1, kFroxD - 1);
  const float4 v0 = tex1.SampleLevel(linearClamp, (xy + float2(0.0, float(k0 * kFroxH))) * tex, 0);
  const float4 v1 = tex1.SampleLevel(linearClamp, (xy + float2(0.0, float(k1 * kFroxH))) * tex, 0);
  return lerp(v0, v1, t - float(k0));
}

[numthreads(GROUP, GROUP, 1)] void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= uint(kFroxW) || id.y >= uint(kFroxH)) return;
  const float reach = a.x, share = a.y;
  const float2 uv = (float2(id.xy) + 0.5) / float2(kFroxW, kFroxH);
  const float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  const float3 dir = normalize(c.xyz + d.xyz * ndc.x + e.xyz * ndc.y);
  float3 lit = 0.0;
  float through = 1.0;
  for (int k = 0; k < kFroxD; k++) {
    const int2 at = int2(id.x, int(id.y) + k * kFroxH);
    float4 cell = tex0.Load(int3(at, 0));
    [branch] if (share < 1.0) {
      const float3 p = b.xyz + dir * froxDepth(float(k) + 0.5, reach);
      const float4 q = float4(p, 1.0);
      const float4 clip = float4(dot(xa, q), dot(xb, q), dot(xc, q), dot(xd, q));
      if (clip.w > 1e-3) {
        const float2 pu = float2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        const float ps = froxSlice(length(p - f.xyz), reach);
        if (all(pu > 0.0) && all(pu < 1.0) && ps < float(kFroxD)) cell = lerp(lastAt(pu, ps), cell, share);
      }
    }
    out1[at] = cell;
    const float dz = froxDepth(float(k + 1), reach) - froxDepth(float(k), reach);
    const float sigma = max(cell.a, 0.0);
    // (Each cell's own light, dimmed by its own mist on the way out.)
    const float keep = exp(-sigma * dz);
    const float part = sigma > 1e-6 ? (1.0 - keep) / sigma : dz;
    lit += through * cell.rgb * part;
    through *= keep;
    out0[at] = float4(lit, through);
  }
}

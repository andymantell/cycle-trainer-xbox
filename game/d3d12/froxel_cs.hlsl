// The volumetric fog, second half: each column of the view's grid
// (froxel.hlsli) summed from the camera out, cell by cell: the light the
// air scatters towards the eye so far, and how much of what lies behind
// still gets through. resolve_cs reads it at each pixel's distance:
// colour * through + scattered.
//
// t0: the cells' light (rgb, per metre) and the mist's density (a, per
// metre), froxel_ps. a: x the reach (m).
// u0: the sums: at slice k, from the camera to the far side of cell k (rgb
// the scattered light, a what gets through).
#include "post_cs.hlsli"
#include "froxel.hlsli"
RWTexture2D<float4> out0 : register(u0);

[numthreads(GROUP, GROUP, 1)] void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= uint(kFroxW) || id.y >= uint(kFroxH)) return;
  const float reach = a.x;
  float3 lit = 0.0;
  float through = 1.0;
  for (int k = 0; k < kFroxD; k++) {
    const int2 at = int2(id.x, int(id.y) + k * kFroxH);
    const float4 c = tex0.Load(int3(at, 0));
    const float dz = froxDepth(float(k + 1), reach) - froxDepth(float(k), reach);
    const float sigma = max(c.a, 0.0);
    // (Each cell's own light, dimmed by its own mist on the way out.)
    const float keep = exp(-sigma * dz);
    const float part = sigma > 1e-6 ? (1.0 - keep) / sigma : dz;
    lit += through * c.rgb * part;
    through *= keep;
    out0[at] = float4(lit, through);
  }
}

// The bounced light (gi_cs), smoothed: its 4 x 4 tile of turning slices
// averaged, each texel weighted by how near its distance is to this one's
// so the light doesn't bleed across edges. As ao_blur_cs.
// t0: the bounce (rgb) and visibility (a); t1: the distance (r).
// a.zw: this target's size.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int2 p = int2(id.xy);
  int2 last = int2(a.zw) - 1;
  if (any(p > last)) return;
  float mid = tex1.Load(int3(p, 0)).r;
  float4 sum = 0.0;
  float wsum = 0.0;
  [unroll] for (int y = -2; y <= 1; y++) {
    [unroll] for (int x = -2; x <= 1; x++) {
      int2 at = clamp(p + int2(x, y), int2(0, 0), last);
      float dist = tex1.Load(int3(at, 0)).r;
      float w = saturate(1.0 - abs(dist - mid) / (mid * 0.04 + 0.05));
      sum += tex0.Load(int3(at, 0)) * w;
      wsum += w;
    }
  }
  out0[p] = wsum > 1e-4 ? sum / wsum : tex0.Load(int3(p, 0));
}

// Ambient occlusion, smoothed: the 4 x 4 tile of ao_ps's turning slices
// averaged, each texel weighted by how near its distance is to this one's
// so the occlusion doesn't bleed across edges. a.zw: this target's size.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int2 p = int2(id.xy);
  int2 last = int2(a.zw) - 1;
  if (any(p > last)) return;
  float2 mid = tex0.Load(int3(p, 0)).rg;
  float sum = 0.0, wsum = 0.0;
  [unroll] for (int y = -2; y <= 1; y++) {
    [unroll] for (int x = -2; x <= 1; x++) {
      float2 s = tex0.Load(int3(clamp(p + int2(x, y), int2(0, 0), last), 0)).rg;
      float w = saturate(1.0 - abs(s.g - mid.g) / (mid.g * 0.04 + 0.05));
      sum += s.r * w;
      wsum += w;
    }
  }
  out0[p] = float4(wsum > 1e-4 ? sum / wsum : mid.r, mid.g, 0, 1);
}

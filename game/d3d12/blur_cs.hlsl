// One direction of a Gaussian blur, 13 taps; run across then down at half
// resolution for the tilt-shift's out-of-focus image.
// c.xy: the target's texel size.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);
[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int2 size = int2(1.0 / c.xy + 0.5);
  if (any(int2(id.xy) >= size)) return;
  float2 uv = (float2(id.xy) + 0.5) * c.xy;
  float3 sum = 0;
  float wsum = 0;
  [unroll] for (int k = -6; k <= 6; k++) {
    float t = float(k) / 6.0;
    float w = exp(-t * t * 2.0);
    sum += tex0.SampleLevel(linearClamp, uv + a.xy * float(k), 0).rgb * w;
    wsum += w;
  }
  out0[id.xy] = float4(sum / wsum, 1.0);
}

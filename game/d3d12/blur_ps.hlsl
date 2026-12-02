// One direction of a Gaussian blur, 13 taps; run across then down at half
// resolution for the tilt-shift's out-of-focus image.
#include "post.hlsli"
float4 main(PIn i) : SV_Target {
  float3 sum = 0;
  float wsum = 0;
  [unroll] for (int k = -6; k <= 6; k++) {
    float t = float(k) / 6.0;
    float w = exp(-t * t * 2.0);
    sum += tex0.SampleLevel(linearClamp, i.uv + a.xy * float(k), 0).rgb * w;
    wsum += w;
  }
  return float4(sum / wsum, 1.0);
}

// Auto exposure: one texel, the multiplier the composite puts on the
// scene. The scene's average brightness is read from the bloom's smallest
// level (already a blurred copy of the whole frame): a log average of a
// grid of it, weighted to the middle where the road and the rider are.
// The exposure that would bring that to a.y (mid grey) is softened by
// b.x (the power: 1 all the way, 0 none) and clamped to a.z..a.w, and the
// last frame's moves towards it by a.x (1: at once).
// t0: the smallest bloom level; t1: last frame's exposure.
#include "post.hlsli"

float4 main(PIn i) : SV_Target {
  float sum = 0, wsum = 0;
  [loop] for (int y = 0; y < 9; y++) {
    [loop] for (int x = 0; x < 16; x++) {
      float2 uv = (float2(x, y) + 0.5) / float2(16, 9);
      float lum = dot(tex0.SampleLevel(linearClamp, uv, 0).rgb, float3(0.2126, 0.7152, 0.0722));
      float2 d = (uv - float2(0.5, 0.55)) * float2(1.0, 1.4);
      float w = exp(-dot(d, d) * 4.0);
      sum += log2(max(lum, 1e-4)) * w;
      wsum += w;
    }
  }
  float average = exp2(sum / wsum);
  float target = clamp(pow(a.y / average, b.x), a.z, a.w);
  float last = max(tex1.Load(int3(0, 0, 0)).r, 1e-3);
  float ex = a.x >= 1.0 ? target : exp2(lerp(log2(last), log2(target), a.x));
  return float4(ex, 0, 0, 1);
}

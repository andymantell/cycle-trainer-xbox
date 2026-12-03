// Ambient occlusion, applied: the part of each pixel's light that came
// from the sky and the ground's bounce (the world wrote it to the aux
// target, world_ps), times how much of it is shut out, taken off the
// scene (the pipeline subtracts what this returns). The half-size
// occlusion is brought up to full size from its four nearest texels,
// weighted by nearness and by distance, so edges stay sharp.
// t0: the aux target; t1: the smoothed occlusion (ao_blur_ps).
// a.x: strength (a power on visibility); a.zw: the occlusion's size.
#include "post.hlsli"

float4 main(PIn i) : SV_Target {
  int2 p = int2(i.pos.xy);
  float4 aux = tex0.Load(int3(p, 0));
  if (dot(aux.rgb, float3(1, 1, 1)) <= 0.0) return float4(0, 0, 0, 0);
  float2 hp = i.pos.xy * 0.5 - 0.5;
  int2 base = int2(floor(hp));
  float2 fr = hp - float2(base);
  int2 last = int2(a.zw) - 1;
  float sum = 0.0, wsum = 0.0;
  [unroll] for (int y = 0; y <= 1; y++) {
    [unroll] for (int x = 0; x <= 1; x++) {
      float2 s = tex1.Load(int3(clamp(base + int2(x, y), int2(0, 0), last), 0)).rg;
      float close = (x == 1 ? fr.x : 1.0 - fr.x) * (y == 1 ? fr.y : 1.0 - fr.y) + 1e-3;
      float w = close / (1e-3 + abs(s.g - aux.a) / max(aux.a, 1.0));
      sum += s.r * w;
      wsum += w;
    }
  }
  float vis = sum / wsum;
  return float4(aux.rgb * (1.0 - pow(saturate(vis), a.x)), 0);
}

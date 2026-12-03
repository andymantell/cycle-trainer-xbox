// The sky: deepest overhead, pale at the true horizon (where the haze has
// the land), and the haze's colour below it. As cycle-trainer drew it with
// a gradient rectangle, in sRGB values, written out as linear HDR.
#include "post.hlsli"
float4 main(PIn i) : SV_Target {
  float hy = c.x, h = c.y;
  float t = saturate((i.pos.y - (hy - h)) / h);
  float3 col = i.pos.y >= hy ? b.rgb : lerp(a.rgb, b.rgb, t);
  // Into the HDR target as the value the tone curve turns back into col.
  return float4(untoned(pow(col, 2.2)), 1);
}

// How much of the sun gets to what stands round the rider (its upper part)
// and to the land, at each column (sky_columns_cs): marched towards the sun
// through the columns. sky_trace_cs lights what it meets by it.
//   a: sky_march.hlsli
//   b: xyz the way to the sun
// t0, t2: the columns, the land. Out u0: x on what stands there, y on the land.
#include "sky_march.hlsli"
RWTexture2D<float4> out0 : register(u0);

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= uint2(a.w, a.w))) return;
  const float2 at = (float2(id.xy) + 0.5) * a.x / a.w;
  const float4 c = columnAt(at);
  const float land = landAt(at);
  // Two rays at once: from what stands here, and from the land.
  const float2 from = float2(c.z > 0.05 ? lerp(max(c.y, land), c.x, 0.75) : land + 1.0, land + 0.3);
  const float flat_ = max(length(b.xz), 1e-3);
  const float2 way = b.xz / flat_;
  const float rise = b.y / flat_;
  float2 lit = b.y > 0.0 ? 1.0 : 0.0;
  float before = 0.0;
  [loop] for (int i = 0; i < 18; i++) {
    const float d = 1.2 * exp2(float(i) * 0.32);  // 1.2 m .. 52
    const float2 p = at + way * d;
    if (any(p < 0.0) || any(p > a.x)) break;
    const float4 k = columnAt(p);
    const float ground = landAt(p);
    const float2 h = from + rise * d;
    const float metres = min((d - before) * sqrt(1.0 + rise * rise), 12.0);
    before = d;
    // (Its own column's other half isn't in its way.)
    const float2 in_ = saturate(h - k.y + 0.5) * saturate(k.x - h + 0.5) * float2(i > 1 ? 1.0 : 0.0, 1.0);
    lit *= 1.0 - in_ * stops(k, metres);
    lit *= saturate(h - ground + 0.7);
  }
  out0[id.xy] = float4(lit, 0, 0);
}

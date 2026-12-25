// What stands round the rider, as columns: from the two maps drawn from
// straight above (the canopy map's highest surfaces, and the lowest), at
// each texel here the span of heights it fills (a crown from its lowest
// leaves to its top, a house from the ground to its roof, a porch only its
// roof), how much of the texel it covers, how much of that is leaves, and
// its colour, all times the cover. For sky_sun_cs and sky_trace_cs.
//
//   a: x source texels to one here, y the maps' near plane, z their depth (m from the top), w this target's size
// t0: the highest surfaces' depth (1: nothing); t1: their colour (a: 1 a
// plant's, a half anything else's); t2: the lowest surfaces' depth.
// Out u0: x the top, y the underside (metres, 0 the maps' top, downwards
// less), z the cover, w the leaves' share; u1: the colour.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);
RWTexture2D<float4> out1 : register(u1);

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= uint2(a.w, a.w))) return;
  const int n = int(a.x);
  float top = 0, low = 0, cover = 0, leaf = 0;
  float3 col = 0;
  [loop] for (int y = 0; y < n; y++) {
    [loop] for (int x = 0; x < n; x++) {
      const int3 p = int3(int2(id.xy) * n + int2(x, y), 0);
      const float d = tex0.Load(p).r;
      if (d >= 0.9999) continue;
      const float4 c = tex1.Load(p);
      top -= a.y + d * a.z;
      low -= a.y + max(tex2.Load(p).r, d) * a.z;
      col += c.rgb;
      leaf += c.a > 0.75 ? 1.0 : 0.0;
      cover += 1.0;
    }
  }
  const float k = 1.0 / float(n * n);  // (all times the cover: sky_march.hlsli columnAt)
  out0[id.xy] = float4(top, low, cover, leaf) * k;
  out1[id.xy] = float4(col * k, 1.0);
}

// The canopy map, blurred for the lit world (world_ps canopyShade): from
// the map of what stands round the rider seen from straight above (depth
// and colour, canopy_vs/ps), at each texel here, over a disc of a few
// metres: how much of it is covered (leaves, crowns, anything standing),
// their mean colour, and the mean height of their tops. Run only when the
// map is drawn again (every few seconds riding).
//
//   a: xy 1 / the source's size, z the disc's radius in source texels
//   b: x the map's top (world y), y its near plane, z its far (m from the top)
//   c: xy this target's size
// t0: the map's depth (0 at the top .. 1 at the far plane; 1 nothing);
// t1: its colour. Out u0: rgb the mean colour times the cover, a the
// cover; u1: r the mean height of the tops (world y), where any.
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);
RWTexture2D<float4> out1 : register(u1);

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= uint2(c.xy))) return;
  float2 size = 1.0 / a.xy;
  float2 at = (float2(id.xy) + 0.5) / c.xy * size;  // in source texels
  float3 col = 0;
  float cover = 0, wsum = 0, top = 0;
  const int kTaps = 5;  // each way from the middle: an 11 x 11 grid over the disc
  [loop] for (int y = -kTaps; y <= kTaps; y++) {
    [loop] for (int x = -kTaps; x <= kTaps; x++) {
      float2 o = float2(x, y) / float(kTaps);
      float r2 = dot(o, o);
      if (r2 > 1.0) continue;
      float w = 1.0 - r2;  // (soft towards the edge)
      int2 p = int2(clamp(at + o * a.z, 0.0, size - 1.0));
      float d = tex0.Load(int3(p, 0)).r;
      float k = d < 0.9999 ? 1.0 : 0.0;
      col += tex1.Load(int3(p, 0)).rgb * k * w;
      top += (b.x - (b.y + d * (b.z - b.y))) * k * w;
      cover += k * w;
      wsum += w;
    }
  }
  out0[id.xy] = float4(col / wsum, cover / wsum);
  out1[id.xy] = float4(cover > 0.0 ? top / cover : -1e6, 0, 0, 0);
}

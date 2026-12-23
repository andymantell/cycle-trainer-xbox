// The depth pyramid (core/geo_cull.h depthPyramid, its twin): the furthest
// depth in each cell of a 512 x 256 grid over the picture, and of four
// coarser grids, all in one texture. A group makes 16 x 16 cells and their
// share of every coarser level, in one go.
//
// t0: the depth buffer; a: its size (xy). u0: the pyramid.
#include "post_cs.hlsli"
RWTexture2D<float> out0 : register(u0);

static const uint2 kGrid = uint2(512, 256);
static const uint2 kAt[5] = {uint2(0, 0), uint2(512, 0), uint2(512, 128), uint2(640, 128), uint2(704, 128)};
groupshared float cell[256];

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 g : SV_GroupThreadID, uint3 group : SV_GroupID) {
  const uint2 size = uint2(a.xy);
  const uint2 from = id.xy * size / kGrid, to = ((id.xy + 1) * size + kGrid - 1) / kGrid;
  float far0 = 0.0;
  [loop] for (uint j = from.y; j < to.y; j++)
    [loop] for (uint i = from.x; i < to.x; i++) far0 = max(far0, tex0.Load(int3(i, j, 0)).r);
  out0[id.xy] = far0;
  cell[g.y * 16 + g.x] = far0;
  [unroll] for (uint l = 1; l < 5; l++) {
    GroupMemoryBarrierWithGroupSync();
    // Each cell's value is kept in its first corner's place.
    const uint step0 = 1u << l, was = step0 >> 1;
    if (all((g.xy & (step0 - 1)) == 0)) {
      const uint k = g.y * 16 + g.x;
      const float m = max(max(cell[k], cell[k + was]), max(cell[k + was * 16], cell[k + was * 17]));
      cell[k] = m;
      out0[kAt[l] + (id.xy >> l)] = m;
    }
  }
}

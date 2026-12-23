// Local exposure's grid, smoothed (local_exposure.hlsli), so what the
// composite reads changes gently over the picture and as it moves.
// a.x < 0.5: across the cells, five of them; else down them, and between
// neighbouring bins (not into the plain sums' slice, which only blurs
// over the screen). Beyond the picture's edge there is nothing: no weight.
// t0: the grid.
#include "post_cs.hlsli"
#include "local_exposure.hlsli"
RWTexture2D<float2> out0 : register(u0);

float2 cellAt(int x, int y, int z) {
  if (x < 0 || x >= kLocalW || y < 0 || y >= kLocalH) return 0.0;
  return tex0.Load(int3(x + z * kLocalW, y, 0)).rg;
}

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= uint(kLocalW * (kLocalBins + 1)) || id.y >= uint(kLocalH)) return;
  const int z = int(id.x) / kLocalW, x = int(id.x) - z * kLocalW, y = int(id.y);
  const float k[5] = {1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0};
  float2 sum = 0.0;
  [unroll] for (int i = 0; i < 5; i++) {
    if (a.x < 0.5) {
      sum += k[i] * cellAt(x + i - 2, y, z);
    } else {
      float2 here = cellAt(x, y + i - 2, z);
      if (z < kLocalBins) {
        here *= 0.5;
        if (z > 0) here += 0.25 * cellAt(x, y + i - 2, z - 1);
        if (z < kLocalBins - 1) here += 0.25 * cellAt(x, y + i - 2, z + 1);
      }
      sum += k[i] * here;
    }
  }
  out0[id.xy] = sum;
}

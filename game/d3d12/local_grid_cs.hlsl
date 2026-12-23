// Local exposure's grid, filled (local_exposure.hlsli): a group for each
// cell, a thread for each of its 8 x 8 samples of the picture, each shared
// between the two bins nearest its brightness. The sums are kept in whole
// numbers, 1024 to one, which threads can add to together.
// t0: the bloom's second level, whatever its size.
#include "post_cs.hlsli"
#include "local_exposure.hlsli"
RWTexture2D<float2> out0 : register(u0);
groupshared int light[kLocalBins + 1];
groupshared int count[kLocalBins + 1];

[numthreads(8, 8, 1)]
void main(uint3 cell : SV_GroupID, uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
  if (gi <= uint(kLocalBins)) {
    light[gi] = 0;
    count[gi] = 0;
  }
  GroupMemoryBarrierWithGroupSync();
  const float2 uv = (float2(id.xy) + 0.5) / (8.0 * float2(kLocalW, kLocalH));
  const float lg = localLog(tex0.SampleLevel(linearClamp, uv, 0).rgb);
  const float at = localBin(lg);
  const uint bin = uint(at);
  const float over = at - float(bin);
  InterlockedAdd(light[bin], int(round(lg * (1.0 - over) * 1024.0)));
  InterlockedAdd(count[bin], int(round((1.0 - over) * 1024.0)));
  InterlockedAdd(light[bin + 1], int(round(lg * over * 1024.0)));
  InterlockedAdd(count[bin + 1], int(round(over * 1024.0)));
  InterlockedAdd(light[kLocalBins], int(round(lg * 1024.0)));
  InterlockedAdd(count[kLocalBins], 1024);
  GroupMemoryBarrierWithGroupSync();
  if (gi <= uint(kLocalBins))
    out0[uint2(cell.x + gi * uint(kLocalW), cell.y)] = float2(float(light[gi]), float(count[gi])) / (1024.0 * 64.0);
}

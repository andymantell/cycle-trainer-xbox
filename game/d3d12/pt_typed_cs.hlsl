// The pipeline test (pipeline_test.cpp): as pt_old, with typed buffers.
Buffer<uint4> from : register(t0);
RWBuffer<uint> to : register(u0);
RWBuffer<uint> count : register(u1);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  const uint4 a = from[id.x];
  if (a.x == 0) return;
  uint k;
  InterlockedAdd(count[1], 1, k);
  to[k] = a.x;
}

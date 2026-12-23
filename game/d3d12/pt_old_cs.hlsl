// The pipeline test (pipeline_test.cpp): an atomic add, its old value the place to write at.
ByteAddressBuffer from : register(t0);
RWByteAddressBuffer to : register(u0);
RWByteAddressBuffer count : register(u1);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  const uint4 a = from.Load4(id.x * 16);
  if (a.x == 0) return;
  uint k;
  count.InterlockedAdd(4, 1, k);
  to.Store4(k * 16, a);
}

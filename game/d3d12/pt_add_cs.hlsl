// The pipeline test (pipeline_test.cpp): an atomic add, its old value not asked for.
ByteAddressBuffer from : register(t0);
RWByteAddressBuffer to : register(u0);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { to.InterlockedAdd(4, from.Load(id.x * 4)); }

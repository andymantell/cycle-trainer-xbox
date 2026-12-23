// The pipeline test (pipeline_test.cpp): raw buffers, no atomics.
ByteAddressBuffer from : register(t0);
RWByteAddressBuffer to : register(u0);
[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { to.Store4(id.x * 16, from.Load4(id.x * 16)); }

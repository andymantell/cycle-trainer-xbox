// The sky's triangle: post_vs's, but at the far plane (depth 1), so it is
// drawn after the world and only where nothing of the world is (the depth
// test skips the rest: the clouds' ray march runs on the sky alone).
#include "post.hlsli"
PIn main(uint id : SV_VertexID) {
  PIn o;
  o.uv = float2((id << 1) & 2, id & 2);
  o.pos = float4(o.uv * float2(2, -2) + float2(-1, 1), 1, 1);
  return o;
}

// The particles (core/particles.h): dust, spray, mud, snow and leaves, a
// little square each facing the camera, one instance each (no vertex buffer
// for the square: its corner from the vertex's number). After the water,
// over the scene (renderer.cpp, 2b).
#include "world.hlsli"

struct PIn {
  float4 posSize : POSITION;  // the middle (world), half the width
  float4 col : COLOR;         // sRGB, alpha
  float4 misc : TEXCOORD;     // turn, kind (0 puff, 1 fleck, 2 leaf), width of height, wet
  uint id : SV_VertexID;
};

struct POut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 side : NORMAL;       // the way out from the middle to this corner (for a rounded normal)
  float2 uv : TEXCOORD0;      // -1..1 across the square, in its own turned frame
  nointerpolation float4 misc : TEXCOORD1;
};

POut main(PIn v) {
  POut o;
  // Two triangles: (0,0) (1,0) (1,1), (0,0) (1,1) (0,1).
  const uint c = v.id % 6;
  float2 q = float2(c == 1 || c == 2 || c == 4 ? 1.0 : -1.0, c == 2 || c == 4 || c == 5 ? 1.0 : -1.0);
  float3 centre = v.posSize.xyz;
  float3 fwd = normalize(centre - camPos);
  float3 right = normalize(float3(fwd.z, 0.0, -fwd.x) + float3(1e-4, 0.0, 0.0));
  float3 up = normalize(cross(fwd, right));
  if (up.y < 0.0) {
    up = -up;
    right = -right;
  }
  // Turned in the picture, and a leaf narrowed as it tumbles edge-on.
  float cs = cos(v.misc.x), sn = sin(v.misc.x);
  float2 p = float2(q.x * v.misc.z, q.y);
  float2 t = float2(cs * p.x - sn * p.y, sn * p.x + cs * p.y);
  float3 off = (right * t.x + up * t.y) * v.posSize.w;
  float3 world = centre + off;
  o.world = world;
  o.col = v.col;
  o.side = right * t.x + up * t.y;
  o.uv = q;
  o.misc = v.misc;
  o.pos = mul(viewProj, float4(world, 1.0));
  o.pos.xy += jitter * o.pos.w;  // (this frame's sub-pixel offset, as the world's)
  return o;
}

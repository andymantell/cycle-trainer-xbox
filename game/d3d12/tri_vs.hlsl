// The G0 spike's triangle: three corners from the vertex index, no buffers.
cbuffer K : register(b0) {
  float2 offset;
  float angle;
  float scale;
  float4 tint;
  float aspect;  // height / width, so the triangle isn't stretched
};

struct VOut {
  float4 pos : SV_Position;
  float4 col : COLOR0;
};

VOut main(uint id : SV_VertexID) {
  static const float2 corners[3] = {float2(0, 1), float2(0.866, -0.5), float2(-0.866, -0.5)};
  static const float3 colours[3] = {float3(1, 0.3, 0.2), float3(0.2, 1, 0.3), float3(0.2, 0.4, 1)};
  float s = sin(angle), c = cos(angle);
  float2 p = corners[id] * scale;
  p = float2(p.x * c - p.y * s, p.x * s + p.y * c);
  VOut o;
  o.pos = float4(p.x * aspect + offset.x, p.y + offset.y, 0, 1);
  o.col = float4(colours[id], 1) * tint;
  return o;
}

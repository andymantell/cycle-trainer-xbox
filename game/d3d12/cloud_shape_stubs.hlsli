// For shaders that use cloud_shape.hlsli's bakers only: its textures'
// readers, never called.
float4 cloudShapeTex(float3 uvw) { return float4(0, 0, 0, 0); }
float4 cloudDetailTex(float3 uvw) { return float4(0, 0, 0, 0); }
float4 cloudMapTex(float2 uv) { return float4(0, 0, 0, 0); }

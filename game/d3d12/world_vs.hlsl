// Every lit thing in the world: position and a colour per vertex. Normals
// come from screen-space derivatives in world_ps (the flat, faceted
// low-poly look), unless the land brings its own (smoothShade).
#include "world.hlsli"

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  // The material again, one weight per layer (1..4, 5..7), interpolated so
  // the shader can blend where a triangle's corners differ.
  float4 matA : MATWEIGHTA;
  float3 matB : MATWEIGHTB;
  float4 curClip : CURCLIP;    // where it is (without the jitter) and was: its motion
  float4 prevClip : PREVCLIP;
  float2 uv : TEXCOORD;
};

VOut main(VIn v) {
  VOut o;
#ifdef IMPOSTOR_PASS
  // (world_imp_vs.hlsl: the far trees' impostors, world.hlsli impostorCorner.)
  float4 frame;
  float4 world = float4(impostorCorner(v, normalize(camPos - impostorCentre(v)), frame), 1.0);
  o.world = world.xyz;
  o.col = v.col;
  o.mat = v.mat.x;
  o.uv = v.uv;
  o.matA = frame;                            // (world_ps reads them as the frames to show)
  o.matB = float3(frac(v.nrm.y), v.nrm.x, 0);  // translucency, size
  o.nrm = float3(0, 1, 0);
  o.pos = mul(viewProj, world);
  o.curClip = o.pos;
  o.prevClip = mul(prevViewProj, world);
  o.pos.xy += jitter * o.pos.w;
#else
  float4 world = swayed(v.pos, v.col.a);
  o.world = world.xyz;
  o.col = v.col;
  o.mat = v.mat.x;
  o.uv = v.uv;
  uint m = v.mat.x;
  o.matA = float4(m == 1, m == 2, m == 3, m == 4);
  o.matB = float3(m == 5, m == 6, m == 7);
  o.nrm = mul((float3x3)model, v.nrm);
  o.pos = mul(viewProj, world);
  o.curClip = o.pos;
  o.prevClip = mul(prevViewProj, swayedAt(v.pos, v.col.a, prevModel, prevTime));
  o.pos.xy += jitter * o.pos.w;  // this frame's sub-pixel offset (resolve_cs)
#endif
  return o;
}

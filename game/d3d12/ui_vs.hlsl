// The 2D over the finished frame (core/draw2d.h): pixels to clip space.
#include "post.hlsli"
struct UIn {
  float2 pos : POSITION;
  float2 uv : TEXCOORD0;
  float4 col : COLOR;
};
struct UOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
  float4 col : COLOR;
};
UOut main(UIn i) {
  UOut o;
  o.pos = float4(i.pos.x * a.x * 2 - 1, 1 - i.pos.y * a.y * 2, 0, 1);  // a.xy: 1 / screen size
  o.uv = i.uv;
  o.col = i.col;
  return o;
}

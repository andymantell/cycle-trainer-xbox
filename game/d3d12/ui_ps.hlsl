// The 2D's colour, with the atlas's coverage (glyphs; solid shapes sample
// its white texel) as alpha; or a picture, from the sheet beside it.
#include "post.hlsli"
struct UOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
  float4 col : COLOR;
};
float4 main(UOut i) : SV_Target {
  if (i.uv.x >= 2) return float4(i.col.rgb * tex1.SampleLevel(linearClamp, i.uv - float2(2, 0), 0).rgb, i.col.a);  // (draw2d.h: kPictureU)
  return float4(i.col.rgb, i.col.a * tex0.SampleLevel(linearClamp, i.uv, 0).r);
}

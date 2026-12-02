// The 2D's colour, with the atlas's coverage (glyphs; solid shapes sample
// its white texel) as alpha.
#include "post.hlsli"
struct UOut {
  float4 pos : SV_Position;
  float2 uv : TEXCOORD0;
  float4 col : COLOR;
};
float4 main(UOut i) : SV_Target {
  return float4(i.col.rgb, i.col.a * tex0.SampleLevel(linearClamp, i.uv, 0).r);
}

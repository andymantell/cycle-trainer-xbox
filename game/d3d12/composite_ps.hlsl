// The finished frame: the sharp image (FXAA'd) blended into the blurred
// one away from the tilt-shift band, then the grade: a little saturation,
// contrast and a vignette. Plus a small badge in the corner while the game
// has no text (the G0/G2 hosts use it for the bridge's state).
#include "post.hlsli"

float3 fxaa(float2 uv, float2 texel) {
  const float3 L = float3(0.299, 0.587, 0.114);
  float3 nw = tex0.SampleLevel(linearClamp, uv + float2(-1.0, -1.0) * texel, 0).rgb;
  float3 ne = tex0.SampleLevel(linearClamp, uv + float2(1.0, -1.0) * texel, 0).rgb;
  float3 sw = tex0.SampleLevel(linearClamp, uv + float2(-1.0, 1.0) * texel, 0).rgb;
  float3 se = tex0.SampleLevel(linearClamp, uv + float2(1.0, 1.0) * texel, 0).rgb;
  float3 m = tex0.SampleLevel(linearClamp, uv, 0).rgb;
  float lnw = dot(nw, L), lne = dot(ne, L), lsw = dot(sw, L), lse = dot(se, L), lm = dot(m, L);
  float lmin = min(lm, min(min(lnw, lne), min(lsw, lse)));
  float lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));
  if (lmax - lmin < 0.04) return m;
  float2 dir = float2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
  float reduce = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
  float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * rcp, -8.0, 8.0) * texel;
  float3 ra = 0.5 * (tex0.SampleLevel(linearClamp, uv + dir * (1.0 / 3.0 - 0.5), 0).rgb +
                     tex0.SampleLevel(linearClamp, uv + dir * (2.0 / 3.0 - 0.5), 0).rgb);
  float3 rb = ra * 0.5 + 0.25 * (tex0.SampleLevel(linearClamp, uv - dir * 0.5, 0).rgb +
                                 tex0.SampleLevel(linearClamp, uv + dir * 0.5, 0).rgb);
  float lb = dot(rb, L);
  return (lb < lmin || lb > lmax) ? ra : rb;
}

float4 main(PIn i) : SV_Target {
  float2 uv = i.uv;
  float2 texel = a.xy;
  float focusY = a.z, bandHalf = a.w, fade = b.x;
  float amount = smoothstep(bandHalf, bandHalf + 0.3, abs(uv.y - focusY));
  float3 col = amount < 0.98 ? fxaa(uv, texel) : float3(0, 0, 0);
  col = lerp(col, tex1.SampleLevel(linearClamp, uv, 0).rgb, amount);
  float l = dot(col, float3(0.299, 0.587, 0.114));
  col = lerp(float3(l, l, l), col, 1.08);
  col = (col - 0.5) * 1.05 + 0.5;
  float2 v = uv - 0.5;
  col *= 1.0 - dot(v, v) * 0.55;
  col = lerp(col, float3(0.97, 0.98, 1.0), fade);
  if (b.y > 0 && i.pos.x < b.y && i.pos.y < b.y) col = c.rgb;
  return float4(saturate(col), 1.0);
}

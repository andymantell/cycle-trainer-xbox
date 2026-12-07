// The finished frame. The HDR scene, times the exposure (exposure_cs),
// tone-mapped and FXAA'd; back to linear to blend with the tilt-shift's
// blurred image away from the focus band and with the bloom; tone-mapped
// again, then the grade: shadows towards the sky's colour and highlights
// towards the sun's, a little saturation, contrast and a vignette.
// Plus a small badge in the corner while the game has no text (the G0/G2
// hosts use it for the bridge's state). Then the 2D (HUD, menus), which
// the main queue drew into an overlay of its own (premultiplied: what
// blending each piece over the last leaves on a clear target), over it all.
// t0: the scene (resolve_cs's history); t1: the blurred scene (half size);
// t2: the bloom (half size); t3: the exposure; t4: the 2D overlay.
// f.xy: the output's texel size; f.z > 0.5: there is 2D to put over it.
#include "post_cs.hlsli"
RWTexture2D<unorm float4> out0 : register(u0);

// One tap of the scene, exposed and tone-mapped: FXAA works on what will be seen.
float3 tap(float2 uv, float ex) { return toned(tex0.SampleLevel(linearClamp, uv, 0).rgb * ex); }

float3 fxaa(float2 uv, float2 texel, float ex) {
  const float3 L = float3(0.299, 0.587, 0.114);
  float3 nw = tap(uv + float2(-1.0, -1.0) * texel, ex);
  float3 ne = tap(uv + float2(1.0, -1.0) * texel, ex);
  float3 sw = tap(uv + float2(-1.0, 1.0) * texel, ex);
  float3 se = tap(uv + float2(1.0, 1.0) * texel, ex);
  float3 m = tap(uv, ex);
  float lnw = dot(nw, L), lne = dot(ne, L), lsw = dot(sw, L), lse = dot(se, L), lm = dot(m, L);
  float lmin = min(lm, min(min(lnw, lne), min(lsw, lse)));
  float lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));
  if (lmax - lmin < 0.04) return m;
  float2 dir = float2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
  float reduce = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
  float rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
  dir = clamp(dir * rcp, -8.0, 8.0) * texel;
  float3 ra = 0.5 * (tap(uv + dir * (1.0 / 3.0 - 0.5), ex) +
                     tap(uv + dir * (2.0 / 3.0 - 0.5), ex));
  float3 rb = ra * 0.5 + 0.25 * (tap(uv - dir * 0.5, ex) +
                                 tap(uv + dir * 0.5, ex));
  float lb = dot(rb, L);
  return (lb < lmin || lb > lmax) ? ra : rb;
}

// Without FXAA (temporal antialiasing has smoothed the edges): a little
// sharpening, to win back what its blending softens. k: how much.
float3 sharpened(float2 uv, float2 texel, float ex, float k) {
  float3 m = tap(uv, ex);
  float3 ring = tap(uv + float2(texel.x, 0), ex) + tap(uv - float2(texel.x, 0), ex) +
                tap(uv + float2(0, texel.y), ex) + tap(uv - float2(0, texel.y), ex);
  return saturate(m * (1.0 + 4.0 * k) - ring * k);
}

float4 composite(float2 uv, float2 pos) {
  float2 texel = a.xy;
  float focusY = a.z, bandHalf = a.w, fade = b.x, bloom = b.z;
  float ex = tex3.Load(int3(0, 0, 0)).r;
  float amount = smoothstep(bandHalf, bandHalf + 0.3, abs(uv.y - focusY));
  float3 sharp = 0;
  if (amount < 0.98) sharp = b.w > 0.5 ? fxaa(uv, texel, ex) : sharpened(uv, texel, ex, c.w);
  float3 hdr = untoned(pow(sharp, 2.2));
  hdr = lerp(hdr, tex1.SampleLevel(linearClamp, uv, 0).rgb * ex, amount);
  hdr = lerp(hdr, tex2.SampleLevel(linearClamp, uv, 0).rgb * ex, bloom);
  float3 col = toned(hdr);
  // The grade, from the light itself: shadows lean to the sky's colour and
  // highlights to the sun's (luminance kept), by d.w.
  float lum = dot(col, float3(0.299, 0.587, 0.114));
  float3 tint = lerp(d.rgb, e.rgb, smoothstep(0.1, 0.9, lum));
  col *= lerp(float3(1, 1, 1), tint, d.w * (1.0 - 4.0 * lum * (1.0 - lum) * 0.5));
  float l = dot(col, float3(0.299, 0.587, 0.114));
  col = lerp(float3(l, l, l), col, 1.08);
  col = (col - 0.5) * 1.05 + 0.5;
  float2 v = uv - 0.5;
  col *= 1.0 - dot(v, v) * 0.55;
  col = lerp(col, float3(0.97, 0.98, 1.0), fade);
  if (b.y > 0 && pos.x < b.y && pos.y < b.y) col = c.rgb;
  return float4(saturate(col), 1.0);
}

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int2 size = int2(1.0 / f.xy + 0.5);
  if (any(int2(id.xy) >= size)) return;
  float2 pos = float2(id.xy) + 0.5;
  float4 col = composite(pos * f.xy, pos);
  if (f.z > 0.5) {
    float4 ui = tex4.Load(int3(id.xy, 0));
    col.rgb = col.rgb * (1.0 - ui.a) + ui.rgb;
  }
  out0[id.xy] = col;
}

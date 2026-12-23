// The finished frame. The HDR scene, times the exposure (exposure_cs),
// tone-mapped and FXAA'd; back to linear to blend with the tilt-shift's
// blurred image away from the focus band and with the bloom; tone-mapped
// again, then the grade: shadows towards the sky's colour and highlights
// towards the sun's, a little saturation, contrast and a vignette.
// Plus a small badge in the corner while the game has no text (the G0/G2
// hosts use it for the bridge's state). Then the 2D (HUD, menus), which
// the main queue drew into an overlay of its own (premultiplied: what
// blending each piece over the last leaves on a clear target), over it all.
// While it rains, the falling rain over the scene, here after the
// antialiasing (which would smear streaks this thin and quick away).
// t0: the scene (resolve_cs's history; its alpha each pixel's distance); t1: the blurred scene (half size);
// t2: the bloom (half size); t3: the exposure; t4: the 2D overlay;
// t5: local exposure's grid (local_exposure.hlsli; e.w how much of it, 0 none; xd.w log2 of the mid grey aimed at).
// f.xy: the output's texel size; f.z > 0.5: there is 2D to put over it.
#include "post_cs.hlsli"
#include "local_exposure.hlsli"
RWTexture2D<unorm float4> out0 : register(u0);

// One tap of the scene, exposed and tone-mapped: FXAA works on what will be seen.
// (f.w > 0.5: the filmic tone curve, tone.hlsli.)
float3 tap(float2 uv, float ex) { return toneCurve(tex0.SampleLevel(linearClamp, uv, 0).rgb * ex, f.w); }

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

// The falling rain (core/weather.h; renderer.cpp sets xa..xd while it
// rains): streaks of drops in four sheets round the camera, 1.5, 3, 6 and
// 12 m out, each a cylinder about it, laid out by bearing (across) and
// height (down), so the rain stays put in the world as the camera turns.
// Each sheet's drops fall in columns, each a streak about the length a
// drop falls in a 1/50 s exposure, recurring down it on its own clock and
// slanted by the wind; nearer sheets fewer, wider and brighter. A sheet
// shows only where the scene is further off than it. Returns how much of
// the drops' light (xd.rgb) the pixel catches.
//   xa: camera forward, how hard it rains (0..1)   xb: right * tan(half fov x), time
//   xc: up * tan(half fov y), the wind's slant      xd: the drops' light (linear)
float rainHash(float x) { return frac(sin(x * 12.9898 + 78.233) * 43758.5453); }
// (Thinner and fainter near the camera than first tried: 0.1.454.12's
// near sheet read as a cartoon downpour.)
static const float kRainSpacing[4] = {0.024, 0.013, 0.008, 0.006};  // radians between columns
static const float kRainWidth[4] = {0.0015, 0.0012, 0.001, 0.0009};
static const float kRainAmp[4] = {0.3, 0.3, 0.28, 0.25};
float rainSheets(float2 uv, float sceneDist) {
  float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  float3 dir = normalize(xa.xyz + xb.xyz * ndc.x + xc.xyz * ndc.y);
  const float rain = xa.w, time = xb.w;
  float bearing = atan2(dir.z, dir.x), height = atan2(dir.y, length(dir.xz));
  float sum = 0.0;
  [unroll] for (int k = 0; k < 4; k++) {
    float r = 1.5 * float(1 << k);
    float s = kRainSpacing[k], len = 0.2 / r, period = len * (2.0 + 3.0 * (1.0 - rain)) * 2.5;
    float across = bearing + height * xc.w;
    float col = floor(across / s), fr = across / s - col;
    float h1 = rainHash(col + k * 31.7), h2 = rainHash(col * 1.7 + k * 7.3), h3 = rainHash(col * 2.3 + 5.1 + k);
    // (Lighter rain: fewer columns falling. Only in front of the scene.)
    float on = (h3 <= 0.35 + 0.6 * rain ? 1.0 : 0.0) * (sceneDist >= r ? 1.0 : 0.0);
    float side = 1.0 - saturate(abs(fr - 0.5 - (h1 - 0.5) * 0.6) * s / kRainWidth[k]);
    // Where down its column the drop is: the fall (7 m/s) as a fraction of
    // the period first, so a long ride's clock keeps its precision.
    float fall = frac(time * (7.0 / r) * (0.85 + 0.3 * h3) / period + h2);
    float t = frac((height + 2.0) / period + fall) * period;
    float down = saturate(t / (len * 0.25)) * (1.0 - saturate((t - len * 0.6) / (len * 0.4))) * (t < len ? 1.0 : 0.0);
    sum += side * down * kRainAmp[k] * on;
  }
  return sum * 0.35;
}

// Local exposure's grid at uv, for a pixel this bright (log2): how many
// stops to lift or lower it. ex: the whole picture's exposure.
float2 localSlice(float2 at, float z) {
  return tex5.SampleLevel(linearClamp, float2(at.x + z * float(kLocalW), at.y) / float2(kLocalW * (kLocalBins + 1), kLocalH), 0).rg;
}
float localStops(float2 uv, float lg, float ex) {
  // (Within the slice by half a cell, so the filter never reads the next one.)
  const float2 at = clamp(uv * float2(kLocalW, kLocalH), 0.5, float2(kLocalW, kLocalH) - 0.5);
  const float bin = localBin(lg), z = floor(bin);
  const float2 mine = lerp(localSlice(at, z), localSlice(at, z + 1.0), bin - z);
  const float2 wide = localSlice(at, float(kLocalBins));
  const float own = mine.y > 1e-4 ? mine.x / mine.y : lg;
  const float base = lerp(own, wide.x / max(wide.y, 1e-4), kLocalWide);
  return localGain(base + log2(ex) - xd.w, lg - base);
}

float4 composite(float2 uv, float2 pos) {
  float2 texel = a.xy;
  float focusY = a.z, bandHalf = a.w, fade = b.x, bloom = b.z;
  const float whole = tex3.Load(int3(0, 0, 0)).r;
  float ex = whole;
  [branch] if (e.w > 0.0) ex *= exp2(e.w * localStops(uv, localLog(tex0.SampleLevel(linearClamp, uv, 0).rgb), whole));
  float amount = smoothstep(bandHalf, bandHalf + 0.3, abs(uv.y - focusY));
  float3 sharp = 0;
  if (amount < 0.98) sharp = b.w > 0.5 ? fxaa(uv, texel, ex) : sharpened(uv, texel, ex, c.w);
  float3 hdr = untoneCurve(pow(sharp, 2.2), f.w);
  hdr = lerp(hdr, tex1.SampleLevel(linearClamp, uv, 0).rgb * ex, amount);
  // (The glow at the whole picture's exposure: the sky's, lifted with the
  // dark woods it falls on, would veil them.)
  hdr = lerp(hdr, tex2.SampleLevel(linearClamp, uv, 0).rgb * whole, bloom);
  [branch] if (xa.w > 0.0) hdr += xd.rgb * ex * rainSheets(uv, tex0.SampleLevel(linearClamp, uv, 0).a);
  float3 col = toneCurve(hdr, f.w);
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

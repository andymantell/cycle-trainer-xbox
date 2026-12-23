// What the two resolves share (resolve_cs, at the 3D picture's size;
// upscale_cs, building the output's): the scene's pixels with the ambient
// occlusion, the bounced light, the fog and the light shafts put on, and
// the history's filter. The constants a, b, c and the textures are as
// resolve_cs says; a.xy is the history's texel.
#include "post_cs.hlsli"
#include "froxel.hlsli"
Texture2D tex8 : register(t8);  // the volumetric fog's sums (froxel_cs)

float3 squash(float3 v) { return v / (1.0 + max(max(v.r, v.g), v.b)); }
float3 unsquash(float3 v) { return v / max(1.0 - max(max(v.r, v.g), v.b), 1e-4); }
float3 toYCoCg(float3 v) {
  return float3(dot(v, float3(0.25, 0.5, 0.25)), dot(v, float3(0.5, 0.0, -0.5)), dot(v, float3(-0.25, 0.5, -0.25)));
}
float3 fromYCoCg(float3 v) { return float3(v.x + v.y - v.z, v.x + v.z, v.x - v.y - v.z); }

// The bounced light at full-size pixel p (distance dist): the quarter-size
// texels round it, weighted by nearness and by distance.
float4 bounced(int2 p, float dist) {
  float2 hp = (float2(p) + 0.5) * 0.25 - 0.5;
  int2 base = int2(floor(hp));
  float2 fr = hp - float2(base);
  int2 last = int2(c.zw) - 1;
  float4 sum = 0.0;
  float wsum = 0.0;
  [unroll] for (int y = 0; y <= 1; y++) {
    [unroll] for (int x = 0; x <= 1; x++) {
      int2 at = clamp(base + int2(x, y), int2(0, 0), last);
      float g = tex7.Load(int3(at, 0)).r;
      float close = (x == 1 ? fr.x : 1.0 - fr.x) * (y == 1 ? fr.y : 1.0 - fr.y) + 1e-3;
      float w = close / (1e-3 + abs(g - dist) / max(dist, 1.0));
      sum += tex6.Load(int3(at, 0)) * w;
      wsum += w;
    }
  }
  return sum / wsum;
}

// The occlusion at full-size pixel p (distance dist), from the half-size
// texels round it.
float nearVisibility(int2 p, float dist) {
  float2 hp = (float2(p) + 0.5) * 0.5 - 0.5;
  int2 base = int2(floor(hp));
  float2 fr = hp - float2(base);
  int2 last = int2(b.zw) - 1;
  float sum = 0.0, wsum = 0.0;
  [unroll] for (int y = 0; y <= 1; y++) {
    [unroll] for (int x = 0; x <= 1; x++) {
      float2 o = tex4.Load(int3(clamp(base + int2(x, y), int2(0, 0), last), 0)).rg;
      float close = (x == 1 ? fr.x : 1.0 - fr.x) * (y == 1 ? fr.y : 1.0 - fr.y) + 1e-3;
      float w = close / (1e-3 + abs(o.g - dist) / max(dist, 1.0));
      sum += o.r * w;
      wsum += w;
    }
  }
  return sum / wsum;
}

// The scene at p with the occlusion taken off; dist: the aux target's distance.
float3 occluded(int2 p, out float dist) {
  float4 aux = tex3.Load(int3(p, 0));
  float3 s = tex0.Load(int3(p, 0)).rgb;
  dist = aux.a;
  if ((b.x <= 0.0 && c.x < 0.5) || dot(aux.rgb, float3(1, 1, 1)) <= 0.0) return s;
  float keep = 1.0;
  [branch] if (b.x > 0.0) keep = pow(saturate(nearVisibility(p, aux.a)), b.x);
  [branch] if (c.x > 0.5) {
    float4 g = bounced(p, aux.a);
    keep = min(keep, g.a) + g.rgb;
  }
  return s - aux.rgb * (1.0 - keep);
}

// The history at uv, Catmull-Rom from 5 bilinear taps (the corners dropped).
float3 history(float2 uv) {
  float2 size = 1.0 / a.xy;
  float2 pos = uv * size;
  float2 t1 = floor(pos - 0.5) + 0.5;
  float2 fr = pos - t1;
  float2 w0 = fr * (-0.5 + fr * (1.0 - 0.5 * fr));
  float2 w1 = 1.0 + fr * fr * (-2.5 + 1.5 * fr);
  float2 w2 = fr * (0.5 + fr * (2.0 - 1.5 * fr));
  float2 w3 = fr * fr * (-0.5 + 0.5 * fr);
  float2 w12 = w1 + w2;
  float2 t0 = (t1 - 1.0) * a.xy, t3 = (t1 + 2.0) * a.xy, t12 = (t1 + w2 / w12) * a.xy;
  float wa = w12.x * w0.y, wb = w0.x * w12.y, wc = w12.x * w12.y, wd = w3.x * w12.y, we = w12.x * w3.y;
  float3 s = tex1.SampleLevel(linearClamp, float2(t12.x, t0.y), 0).rgb * wa +
             tex1.SampleLevel(linearClamp, float2(t0.x, t12.y), 0).rgb * wb +
             tex1.SampleLevel(linearClamp, t12, 0).rgb * wc +
             tex1.SampleLevel(linearClamp, float2(t3.x, t12.y), 0).rgb * wd +
             tex1.SampleLevel(linearClamp, float2(t12.x, t3.y), 0).rgb * we;
  return max(s / (wa + wb + wc + wd + we), 0.0);
}

// The volumetric fog's sums (froxel_cs, t8, when b.y has 2) at screen uv
// and distance dist: between the two slices either side, each read with
// the hardware's filter across the screen (kept inside its own slice).
float4 froxelAt(float2 uv, float dist) {
  const float reach = c.y;
  const float s = froxSlice(min(dist, reach), reach);  // (the sky: the whole reach)
  const float2 xy = clamp(uv * float2(kFroxW, kFroxH), 0.5, float2(kFroxW, kFroxH) - 0.5);
  const float2 tex = 1.0 / float2(kFroxW, kFroxH * kFroxD);
  // (Slice k holds the sums to its far side, slice coordinate k + 1.)
  const float t = s - 1.0;
  const int k0 = int(floor(t));
  const float f = t - float(k0);
  float4 v0 = float4(0.0, 0.0, 0.0, 1.0);
  if (k0 >= 0) v0 = tex8.SampleLevel(linearClamp, (xy + float2(0.0, float(k0 * kFroxH))) * tex, 0);
  const float4 v1 = tex8.SampleLevel(linearClamp, (xy + float2(0.0, float(min(k0 + 1, kFroxD - 1) * kFroxH))) * tex, 0);
  return lerp(v0, v1, f);
}

// Everything at the 3D picture's pixel q (texel: 1 / its size) once lit:
// the occlusion off, the air in front of it added, squashed; its distance
// in w. What both resolves (resolve_cs, upscale_cs) read their pixels by.
float4 litAt(int2 q, float2 texel) {
  float dist;
  float3 lit = occluded(q, dist);
  const float2 uv = (float2(q) + 0.5) * texel;
  if (b.y > 1.5) {
    // The volumetric fog (froxel_cs): the air between the camera and
    // this pixel, at its distance in the grid.
    const float4 fog = froxelAt(uv, dist);
    lit = lit * fog.a + fog.rgb;
  }
  // (The beams on top: per pixel, so fine ones through the branches
  // show; in the grid they came out a smooth glow, Xbox 82af736.)
  if (fmod(b.y, 2.0) > 0.5) lit += tex5.SampleLevel(linearClamp, uv, 0).rgb;
  return float4(squash(clamp(lit, 0.0, 65000.0)), dist);
}

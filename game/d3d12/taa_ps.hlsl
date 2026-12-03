// Temporal antialiasing: each frame is drawn a sub-pixel off from the last
// (world_vs's jitter, a Halton (2, 3) sequence), and this blends it into the
// history of earlier frames, so edges, thin things and fine texture settle
// over a few frames instead of crawling.
//
// The history is fetched where each pixel was last frame (the world's
// motion target, taken from whichever of the 3 x 3 round it is nearest the
// camera, so edges carry their own motion), with a Catmull-Rom filter so
// it stays sharp. Whatever it says is clipped towards the box of colours
// round the pixel this frame (variance clipping in YCoCg, after Salvi
// 2016), so what has moved or newly come into view doesn't ghost. All of
// that in a compressed space (Karis 2014: c / (1 + max(c))) so a few very
// bright pixels don't dominate.
//
// t0: this frame; t1: the history; t2: motion (uv per frame); t3: aux
// (distance in alpha). a: texel (xy), this frame's weight, 1: no history.
#include "post.hlsli"

float3 squash(float3 v) { return v / (1.0 + max(max(v.r, v.g), v.b)); }
float3 unsquash(float3 v) { return v / max(1.0 - max(max(v.r, v.g), v.b), 1e-4); }
float3 toYCoCg(float3 v) {
  return float3(dot(v, float3(0.25, 0.5, 0.25)), dot(v, float3(0.5, 0.0, -0.5)), dot(v, float3(-0.25, 0.5, -0.25)));
}
float3 fromYCoCg(float3 v) { return float3(v.x + v.y - v.z, v.x + v.z, v.x - v.y - v.z); }

float3 current(int2 p) {
  int2 last = int2(1.0 / a.xy) - 1;
  return squash(clamp(tex0.Load(int3(clamp(p, int2(0, 0), last), 0)).rgb, 0.0, 65000.0));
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

float4 main(PIn i) : SV_Target {
  int2 p = int2(i.pos.xy);
  int2 last = int2(1.0 / a.xy) - 1;
  float3 now = current(p);
  if (a.w > 0.5) return float4(unsquash(now), 1.0);
  float3 m1 = 0, m2 = 0;
  float nearest = 1e9;
  int2 nearestAt = p;
  [unroll] for (int y = -1; y <= 1; y++) {
    [unroll] for (int x = -1; x <= 1; x++) {
      int2 q = clamp(p + int2(x, y), int2(0, 0), last);
      float3 v = toYCoCg(current(q));
      m1 += v;
      m2 += v * v;
      float dist = tex3.Load(int3(q, 0)).a;
      if (dist < nearest) {
        nearest = dist;
        nearestAt = q;
      }
    }
  }
  float3 mean = m1 / 9.0;
  float3 sigma = sqrt(abs(m2 / 9.0 - mean * mean)) * 1.25;
  float2 prevUv = i.uv - tex2.Load(int3(nearestAt, 0)).rg;
  if (any(prevUv < 0.0) || any(prevUv > 1.0)) return float4(unsquash(now), 1.0);
  float3 h = toYCoCg(squash(history(prevUv)));
  // Clip the history towards the middle of the box until it's inside.
  float3 ext = sigma + 1e-5;
  float3 off = h - mean;
  float3 unit = abs(off / ext);
  float out_ = max(unit.x, max(unit.y, unit.z));
  if (out_ > 1.0) h = mean + off / out_;
  float3 blended = lerp(fromYCoCg(h), now, a.z);
  return float4(unsquash(blended), 1.0);
}

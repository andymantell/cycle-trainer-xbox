// The volumetric clouds' half-size picture, built up over frames: last
// frame's picture, moved to where each direction now is on screen (the
// clouds are far enough off that the camera's turn is all that moves
// them), kept within what this frame's freshly marched pixels round it
// say (so moving cloud doesn't smear), and, where this frame marched the
// pixel itself (one of each 2 x 2, clouds_cs), a little of the new march
// mixed in.
//
// Each march starts its steps at a different offset each frame, so one
// alone is noisy (most of all low down, where the steps are hundreds of
// metres long). Mixing half of each new march in, as this did first,
// left that noise on screen as a shimmer (Andy on the Xbox, 2026-12-13).
// Now each pixel keeps a long running average (a new march counts for
// kFresh), the history is kept within the spread of the fresh pixels
// round it (mean +- kSpread sigma over 3 x 3 of them, not their min and
// max, which let single noisy ones through), it is resampled sharply
// (Catmull-Rom: a long average of bilinear resamples goes soft while the
// camera turns), and all of it is in squashed colour so a bright sunlit
// edge doesn't flicker more than the rest.
//
//   a: camera forward, valid (1: last frame's picture can be used)
//   b: right * tan(half fov x), this frame's pixel in the block x
//   c: up * tan(half fov y), y
//   d e f: last frame's forward, right, up (as a b c)
//   xa: the half picture's size, the quarter's
cbuffer Post : register(b0) { float4 a, b, c, d, e, f, xa, xb, xc, xd; };
Texture2D fresh : register(t0);
Texture2D lastPic : register(t1);
SamplerState linearClamp : register(s0);
RWTexture2D<float4> outTex : register(u0);

static const float kFresh = 0.08;   // how much of a new march goes in (0.15 flickered
                                    // more; clouds change slowly: Andy 2026-12-16)
static const float kSpread = 1.25;  // the history's leeway, in sigmas

float lum3(float3 v) { return dot(v, float3(0.2126, 0.7152, 0.0722)); }
// Squashed: light / (1 + its brightness), so it lies in 0..1.
float4 squash(float4 v) { return float4(v.rgb / (1.0 + lum3(v.rgb)), v.a); }
float4 unsquash(float4 v) { return float4(v.rgb / max(1.0 - lum3(v.rgb), 1e-3), v.a); }

// Last frame's picture at uv, Catmull-Rom from 5 bilinear taps (the
// corners dropped), as resolve_cs.
float4 lastAt(float2 uv, float2 halfSz) {
  float2 texel = 1.0 / halfSz;
  float2 pos = uv * halfSz;
  float2 t1 = floor(pos - 0.5) + 0.5;
  float2 fr = pos - t1;
  float2 w0 = fr * (-0.5 + fr * (1.0 - 0.5 * fr));
  float2 w1 = 1.0 + fr * fr * (-2.5 + 1.5 * fr);
  float2 w2 = fr * (0.5 + fr * (2.0 - 1.5 * fr));
  float2 w3 = fr * fr * (-0.5 + 0.5 * fr);
  float2 w12 = w1 + w2;
  float2 t0 = (t1 - 1.0) * texel, t3 = (t1 + 2.0) * texel, t12 = (t1 + w2 / w12) * texel;
  float wa = w12.x * w0.y, wb = w0.x * w12.y, wc = w12.x * w12.y, wd = w3.x * w12.y, we = w12.x * w3.y;
  float4 s = squash(lastPic.SampleLevel(linearClamp, float2(t12.x, t0.y), 0)) * wa +
             squash(lastPic.SampleLevel(linearClamp, float2(t0.x, t12.y), 0)) * wb +
             squash(lastPic.SampleLevel(linearClamp, t12, 0)) * wc +
             squash(lastPic.SampleLevel(linearClamp, float2(t3.x, t12.y), 0)) * wd +
             squash(lastPic.SampleLevel(linearClamp, float2(t12.x, t3.y), 0)) * we;
  return saturate(s / (wa + wb + wc + wd + we));
}

[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
  float2 halfSz = xa.xy, quarter = xa.zw;
  if (float(id.x) >= halfSz.x || float(id.y) >= halfSz.y) return;
  float2 px = float2(id.xy);
  float2 uv = (px + 0.5) / halfSz;
  float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  float3 dir = normalize(a.xyz + b.xyz * ndc.x + c.xyz * ndc.y);
  // This frame's marched pixels: this one's own, if it is one, and the
  // 3 x 3 round it (a fresh texel q sits on the half picture's pixel
  // 2 q + the block's pixel).
  int2 q = int2(id.xy >> 1);
  bool mine = all(int2(id.xy) == q * 2 + int2(b.w, c.w));
  float4 now = squash(fresh.Load(int3(q, 0)));
  int2 qc = int2(round((px - float2(b.w, c.w)) / 2.0));
  float4 m1 = 0.0, m2 = 0.0;
  [unroll] for (int k = 0; k < 9; k++) {
    float4 v = squash(fresh.Load(int3(clamp(qc + int2(k % 3 - 1, k / 3 - 1), int2(0, 0), int2(quarter) - 1), 0)));
    m1 += v, m2 += v * v;
  }
  m1 /= 9.0;
  float4 sigma = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));
  float4 result;
  // Where this direction was on screen last frame.
  float z = dot(dir, d.xyz);
  float2 pndc = float2(dot(dir, e.xyz) / (dot(e.xyz, e.xyz) * z), dot(dir, f.xyz) / (dot(f.xyz, f.xyz) * z));
  float2 puv = float2(pndc.x * 0.5 + 0.5, 0.5 - pndc.y * 0.5);
  bool have = a.w > 0.5 && z > 0.0 && all(puv > 0.0) && all(puv < 1.0);
  if (!have) {
    // New to the picture: the mean of the marches round it, not its own. One
    // march's offset pattern showed as ripples in far cloud, and at kFresh
    // took a second to fade (Xbox f07a43f, the view swinging); over 3 x 3 the
    // offsets are spread evenly.
    // (Four taps between them rather than m1, which steps a block at a time.)
    float2 at = (px - float2(b.w, c.w)) / 2.0 + 0.5;
    result = 0.0;
    [unroll] for (int j = 0; j < 4; j++)
      result += 0.25 * squash(fresh.SampleLevel(linearClamp, (at + float2(j % 2, j / 2) * 1.5 - 0.75) / quarter, 0));
  } else {
    float4 prev = clamp(lastAt(puv, halfSz), m1 - kSpread * sigma - 0.002, m1 + kSpread * sigma + 0.002);
    result = mine ? lerp(prev, now, kFresh) : prev;
  }
  outTex[id.xy] = unsquash(result);
}

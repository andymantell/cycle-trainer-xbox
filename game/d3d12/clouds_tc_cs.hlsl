// The volumetric clouds' half-size picture: this frame's quarter (from
// clouds_cs) where it was marched, and elsewhere last frame's picture,
// moved to where each direction now is on screen (the clouds are far
// enough off that the camera's turn is all that moves them), kept within
// what the fresh pixels round it say, so moving cloud doesn't smear.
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

[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
  float2 halfSz = xa.xy, quarter = xa.zw;
  if (float(id.x) >= halfSz.x || float(id.y) >= halfSz.y) return;
  float2 px = float2(id.xy);
  float2 uv = (px + 0.5) / halfSz;
  float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  float3 dir = normalize(a.xyz + b.xyz * ndc.x + c.xyz * ndc.y);
  // This frame's marched pixels: this one's own, if it is one, and the
  // four round it (a fresh texel q sits on the half picture's pixel
  // 2 q + the block's pixel).
  int2 q = int2(id.xy >> 1);
  bool mine = all(int2(id.xy) == q * 2 + int2(b.w, c.w));
  float4 now = fresh.Load(int3(q, 0));
  float2 fq = (px - float2(b.w, c.w)) / 2.0;
  float4 near = fresh.SampleLevel(linearClamp, (fq + 0.5) / quarter, 0);
  int2 q0 = int2(floor(fq));
  float4 lo = float4(1e9, 1e9, 1e9, 1e9), hi = float4(-1e9, -1e9, -1e9, -1e9);
  [unroll] for (int k = 0; k < 4; k++) {
    float4 v = fresh.Load(int3(clamp(q0 + int2(k & 1, k >> 1), int2(0, 0), int2(quarter) - 1), 0));
    lo = min(lo, v), hi = max(hi, v);
  }
  float4 result;
  // Where this direction was on screen last frame.
  float z = dot(dir, d.xyz);
  float2 pndc = float2(dot(dir, e.xyz) / (dot(e.xyz, e.xyz) * z), dot(dir, f.xyz) / (dot(f.xyz, f.xyz) * z));
  float2 puv = float2(pndc.x * 0.5 + 0.5, 0.5 - pndc.y * 0.5);
  bool have = a.w > 0.5 && z > 0.0 && all(puv > 0.0) && all(puv < 1.0);
  if (!have) {
    result = mine ? now : near;
  } else {
    float4 prev = lastPic.SampleLevel(linearClamp, puv, 0);
    if (mine) {
      result = lerp(prev, now, 0.5);
    } else {
      // Kept within the fresh pixels round it, a little widened.
      float4 pad = (hi - lo) * 0.25 + 0.01;
      result = clamp(prev, lo - pad, hi + pad);
    }
  }
  outTex[id.xy] = result;
}

// Motion blur: each pixel smeared along the way it moved this frame, as a
// film camera's shutter would (step 4 of "next level of realism": at a
// locked 30 fps, 33 ms apart, frames without it judder; a
// shutter open for part of the frame (renderer.cpp kShutter: 0.3; half,
// as film, smeared the near ground in the chase view) streaks that share).
//
// The motion is the world's motion target (uv per frame, world_ps: the
// camera's and each thing's own), and for the sky, which writes none, the
// camera's turn (last frame's view and projection over this one's, for a
// point at infinity). Samples along it are weighted by how fast they move
// themselves, so what keeps still on the screen (the rider, followed by the
// camera) neither blurs nor smears into the land streaming past behind.
// Runs after the resolve (antialiasing), so the history it reads is sharp
// and its blur never feeds back into the next frame's.
//
// t0: the resolved scene (alpha: the pixel's distance, kFarAux for sky);
// t1: motion (uv per frame).
// a: texel (xy), the shutter (share of the frame's motion), the longest
// streak in pixels. b.x: the most samples along it; b.yz: the motion target's size
// (smaller than the scene when that was upscaled: upscale_cs).
// e, f, xa, xb: rows of the camera's reprojection (last frame's view and
// projection times this one's inverse), for the sky.
// u0: the scene, blurred (alpha kept: the composite's rain reads it).
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);

static const float kSkyFrom = 60000.0;  // (renderer.cpp kFarAux is 65000)

// Where a pixel's own motion carried it this frame, in pixels.
float2 motionPx(float2 uv, float dist) {
  float2 v;
  if (dist >= kSkyFrom) {
    // (The sky: a direction, so the camera's move doesn't count, its turn does.)
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    float4 prev = float4(dot(e, clip), dot(f, clip), dot(xa, clip), dot(xb, clip));
    float2 pn = prev.xy / max(abs(prev.w), 1e-6) * sign(prev.w);
    float2 prevUv = float2(pn.x * 0.5 + 0.5, 0.5 - pn.y * 0.5);
    v = uv - prevUv;
  } else {
    v = tex1.Load(int3(int2(uv * b.yz), 0)).rg;
  }
  return v / a.xy * a.z;
}

[numthreads(GROUP, GROUP, 1)] void main(uint3 id : SV_DispatchThreadID) {
  uint w, h;
  out0.GetDimensions(w, h);
  if (id.x >= w || id.y >= h) return;
  const float2 uv = (float2(id.xy) + 0.5) * a.xy;
  const float4 centre = tex0.Load(int3(id.xy, 0));
  float2 m = motionPx(uv, centre.a);
  float len = length(m);
  if (len < 0.75) {
    out0[id.xy] = centre;
    return;
  }
  if (len > a.w) m *= a.w / len, len = a.w;
  // A sample every pixel and a half: too close to show as steps. (Fewer,
  // jittered per pixel, left a checkerboard on the edges of moving trunks,
  // which the composite's sharpening then brought out: Xbox 8b901e18.)
  const int n = int(clamp(ceil(len / 1.5), 4.0, b.x));
  float wsum = 0.1 * float(n);
  float3 sum = centre.rgb * wsum;
  for (int i = 0; i < n; i++) {
    const float t = (float(i) + 0.5) / float(n) - 0.5;
    const float2 q = uv + m * t * a.xy;
    const float4 s = tex0.SampleLevel(linearClamp, q, 0);
    // (A sample that moves less than this pixel counts less: the still
    // rider isn't dragged over the land.)
    const float wq = saturate(length(motionPx(q, s.a)) / len * 1.25);
    sum += s.rgb * wq;
    wsum += wq;
  }
  out0[id.xy] = float4(sum / wsum, centre.a);
}

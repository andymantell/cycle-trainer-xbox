// The volumetric clouds' march (cloud_shape.hlsli), at a quarter of the
// picture's size: each frame one pixel of every 2 x 2 block of the half-size
// cloud picture, in turn (clouds_tc_cs fills in the rest from the frames
// before, clouds_tc_cs averaging them). Day only. Out: the clouds' light (premultiplied, hazed into the
// sky with distance) and how much of the sky behind shows.
//
//   a: camera forward, time      b: right * tan(half fov x), the frame's number
//   c: up * tan(half fov y), a front's depth (0 none)   d: towards the sun, camera x
//   e: the sky table's scale, camera z            f: the sun's light above the cloud, the sky's greying (cloud)
//   xa: CloudLook (cover, base, top, sigma)     xb: (base shade, rain, wind x, wind z)
//   xc, xd: two halves to each (twoHalves), but for xc.z. The constants stop at
//   40 numbers: with 48 the Xbox's driver dies making the pipelines.
//   xc: this frame's pixel in the block (x, y); the half picture's size;
//       a front's leading edge (a float); the way it travels (x, z) (CloudSky)
//   xd: the sky's light into the land's shade (FrameCb skyColor) and the
//       front's rain; its cloud, CloudSky's storm
//   (With a front, xa and xb are the sky's outside it, and xb.y the rain where the rider is.)
#include "atmosphere.hlsli"
cbuffer Post : register(b0) { float4 a, b, c, d, e, f, xa, xb; uint4 xc, xd; };
float2 twoHalves(uint v) { return float2(f16tof32(v & 0xffff), f16tof32(v >> 16)); }
Texture2D skyLut : register(t0);
Texture3D shapeTex : register(t1);
Texture3D detailTex : register(t2);
Texture2D mapTex : register(t3);
SamplerState linearClamp : register(s0);
SamplerState linearWrap : register(s1);
RWTexture2D<float4> outTex : register(u0);
float4 cloudShapeTex(float3 uvw) { return shapeTex.SampleLevel(linearWrap, uvw, 0); }
float4 cloudDetailTex(float3 uvw) { return detailTex.SampleLevel(linearWrap, uvw, 0); }
float4 cloudMapTex(float2 uv) { return mapTex.SampleLevel(linearWrap, uv, 0); }
#include "cloud_shape.hlsli"

// The sky along way, greyed under cloud as sky_ps greys it.
float3 skyAlongDir(float3 way) {
  float3 look = normalize(float3(way.x, max(way.y, 0.0), way.z));
  float3 s = skyLut.SampleLevel(linearClamp, lutUv(look, atan2(d.z, d.x)), 0).rgb * e.rgb;
  float grey = dot(s, float3(0.2126, 0.7152, 0.0722));
  return lerp(s, grey * float3(0.93, 0.97, 1.0) * (1.0 - 0.3 * f.w), f.w * 0.85);
}

[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {
  float2 halfSz = twoHalves(xc.y);
  float2 px = float2(id.xy) * 2.0 + twoHalves(xc.x);
  if (px.x >= halfSz.x || px.y >= halfSz.y) return;
  float2 uv = (px + 0.5) / halfSz;
  float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  float3 dir = normalize(a.xyz + b.xyz * ndc.x + c.xyz * ndc.y);
  // (Under the horizon the land covers it; but a front's rain comes down
  // past the edge of the sea, a little below the level.)
  if (dir.y < (c.w > 0.0 ? -0.08 : 0.0)) {
    outTex[id.xy] = float4(0, 0, 0, 1);
    return;
  }
  float3 sun = normalize(d.xyz);
  float3 skyCol = float3(twoHalves(xd.x), twoHalves(xd.y).x);
  float3 cam = float3(d.w, 0.0, e.w);
  // The sky's light on the tops (looking up) and into the bases.
  float3 ambTop = skyAlongDir(float3(0.0, 1.0, 0.001)) * 0.6 + skyAlongDir(normalize(float3(sun.x, 0.3, sun.z))) * 0.4;
  // Under a grey sky, the light the land's shade gets (xd: the weather
  // brightens it as the cloud spreads the sun round), which the sky table
  // alone leaves too dark: an overcast deck is grey, not black.
  ambTop = lerp(ambTop, skyCol, saturate(f.w * 1.2));
  float3 ambBase = ambTop * xb.x;
  // Where the march's steps start: a different offset each pixel, and
  // each time this pixel is marched (every 4th frame) the next of a
  // golden-ratio sequence, so its running average (clouds_tc_cs) covers
  // the step evenly. (Counting every frame instead stepped each pixel's
  // offset by 2.47: a poorer spread, and so more shimmer.)
  float jitter = frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))) + floor(b.w / 4.0) * 0.618034);
  float depth;
  CloudSky ks;
  ks.look0 = xa;
  ks.look1 = xb;
  ks.storm = float4(twoHalves(xd.z), twoHalves(xd.w));
  ks.front = float4(twoHalves(xc.w), asfloat(xc.z), c.w);
  ks.at = cam.xz;
  ks.stormRain = twoHalves(xd.y).y;
  float4 cl = cloudMarch(cam, dir, sun, f.rgb, ambTop, ambBase, ks, jitter, depth);
  // Far cloud fades into the haze, towards the sky behind it; in a
  // shower towards the dim light of the rain-filled air under the cells,
  // not the bright sky (which washed the dark bases out to a flat grey).
  // (The bright band low down is the mist veil's, sky_ps.)
  float haze = 1.0 - exp(-depth / 20000.0);
  float3 sky = lerp(skyAlongDir(dir), ambTop * 0.3, xb.y * cloudRainNear(depth * length(dir.xz)));
  cl.rgb = lerp(cl.rgb, sky * (1.0 - cl.a), haze);
  // Rain hanging under the cells, between them and the camera's sky.
  // (A front's is under its cloud's base, lower than any cloud along the
  // same line of sight, so nearer: in front of them all.)
  if (c.w > 0.0) {
    float4 rc = cloudShafts(cam, dir, 25000.0, sun, f.rgb, skyCol, ks, jitter);
    cl = float4(cl.rgb * rc.a + rc.rgb, cl.a * rc.a);
  } else {
    float4 rc = cloudRainCurtains(cam, dir, ambBase, xa, xb, jitter);
    cl = float4(cl.rgb + cl.a * rc.rgb, cl.a * rc.a);
  }
  outTex[id.xy] = cl;
}

// The sky as each point round the rider sees it (sky_field.hlsli): from a
// grid of points over the land, marched out twelve ways across the columns
// of what stands there (sky_columns_cs) and the land, then on across the
// stage's land to its skyline (core/sky_map.h). Each way's quarter circle
// from level to overhead is in eight parts, and each keeps how much of the
// sky still shows through it; whatever takes some of it away puts its own
// light there instead, as lit by the sun (sky_sun_cs) and the sky.
// Run only when the canopy map is drawn again (every 8 m ridden).
//
//   a: sky_march.hlsli
//   b: xyz the way to the sun, w how much of it comes down (0..1, less under cloud)
//   c: rgb the sun's light, w the grid's points a side
//   d: rgb the sky's light
//   e: rgb the ground's light, w the stage's land is there (1) or not
//   f: xy the maps' corner in the stage's land (0..1), zw one metre there
//   xa: x the maps' top (world y), yz the first row and column of points this time (a few a frame)
// t0: the columns, t1: their colour, t2: the land's depth, t3: the sun on them, t4: the stage's land (world y)
// Out u0: the visibility, u1: rgb the light of what hides it, a the point's weight; both times the weight.
#include "sky_march.hlsli"
#include "sky_field.hlsli"
RWTexture3D<float4> out0 : register(u0);
RWTexture3D<float4> out1 : register(u1);

static const int kWays = 12;
static const float kTurn = 6.2831853 / 12.0;
// The eight parts' edges (radians), and at their middles the cosine and sine.
static const float kPart = 1.5707963 / 8.0;
static const float4 kCosA = float4(0.99518, 0.95694, 0.88192, 0.77301), kCosB = float4(0.63439, 0.47140, 0.29028, 0.09802);
static const float4 kSinA = float4(0.09802, 0.29028, 0.47140, 0.63439), kSinB = float4(0.77301, 0.88192, 0.95694, 0.99518);
// Their share of the whole sphere, all twelve ways together: half the difference of the edges' sines.
static const float4 kAreaA = float4(0.097545, 0.093797, 0.086443, 0.075768), kAreaB = float4(0.062182, 0.046204, 0.028450, 0.009606);

// How much of each part lies between the angles lo and hi (in parts, 0..8).
float4 between(float lo, float hi, float4 part) { return saturate(min(hi, part + 1.0) - max(lo, part)); }

// (A layer to a group: a group runs on one of the GPU's compute units, and
// with all fourteen in it a part of the grid was seven groups, so most of
// the GPU sat idle for it: 2 to 5 ms a part on the Xbox, 2026-12-25.)
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  const uint3 id = tid + uint3(uint(xa.z), uint(xa.y), 0);
  if (any(id.xy >= uint2(c.w, c.w))) return;
  const float2 at = (float2(id.xy) + 0.5) * a.x / c.w;
  const float w = (float(id.z) + 0.5) / kSkyLayers;
  const float land = landAt(at);
  const float y = land + w * w * kSkyTop;
  const float4 here = columnAt(at);
  // (Inside a house or a rock: no point the light is wanted at.)
  const float inside = here.z * (1.0 - here.w) * saturate((y - here.y) * 4.0 + 1.0) * saturate((here.x - y) * 4.0);
  const float weight = max(1.0 - smoothstep(0.3, 0.7, inside), 0.002);

  const float flat_ = max(length(b.xz), 1e-3);
  const float3 leafSun = c.rgb * (b.w * 0.45) + d.rgb * 0.7;
  const float4 kA = float4(0, 1, 2, 3), kB = float4(4, 5, 6, 7);
  float4 vis = 0;
  float3 light = 0;
  [loop] for (int i = 0; i < kWays; i++) {
    // (The layers' ways lie between each other's.)
    const float turn = (float(i) + 0.5 + 0.5 * float(id.z & 1)) * kTurn;
    const float2 way = float2(cos(turn), sin(turn));
    const float facing = saturate(-dot(way, b.xz)) * 0.9 + 0.25 * b.w;  // (what is seen that way faces back here)
    float4 openA = 1.0, openB = 1.0;
    float before = 0.0;
    [loop] for (int s = 0; s < 16; s++) {
      const float dist = 0.7 * exp2(float(s) * 0.42);  // 0.7 m .. 55
      const float2 p = at + way * dist;
      if (any(p < 0.0) || any(p > a.x)) break;
      const float step_ = dist - before;
      before = dist;
      const float4 k = columnAt(p);
      const float2 lit = tex3.SampleLevel(linearClamp, p / a.x, 0).rg;
      // The land's rise that way.
      const float hill = atan2(landAt(p) - y, dist) / kPart;
      float4 tA = between(0.0, hill, kA), tB = between(0.0, hill, kB);
      const float3 landLight = e.rgb * (0.45 + 1.1 * lit.y * facing);
      light += landLight * (dot(openA * tA, kAreaA) + dot(openB * tB, kAreaB));
      openA *= 1.0 - tA, openB *= 1.0 - tB;
      [branch] if (k.z > 0.01) {
        const float lo = atan2(k.y - y, dist) / kPart, hi = atan2(k.x - y, dist) / kPart;
        // The metres of it each part passes through: across it, or out of its top.
        const float thick = max(k.x - k.y, 2.5);
        const float4 mA = min(step_ / kCosA, thick / kSinA), mB = min(step_ / kCosB, thick / kSinB);
        const float cover = k.z * inMap(p);
        tA = between(lo, hi, kA) * cover * lerp(1.0, 1.0 - exp(-kLeafStops * mA), k.w);
        tB = between(lo, hi, kB) * cover * lerp(1.0, 1.0 - exp(-kLeafStops * mB), k.w);
        const float3 col = tex1.SampleLevel(linearClamp, p / a.x, 0).rgb / k.z;
        const float3 its = col * lerp(c.rgb * (lit.x * facing * 0.8) + d.rgb * 0.4, leafSun, k.w);
        light += its * (dot(openA * tA, kAreaA) + dot(openB * tB, kAreaB));
        openA *= 1.0 - tA, openB *= 1.0 - tB;
      }
      if (dot(openA + openB, 1.0) < 0.02) break;  // (nothing more to see that way)
    }
    // The stage's land beyond, to the skyline.
    [branch] if (e.w > 0.5) {
      float rise = -1.0;
      [loop] for (int far = 0; far < 9; far++) {
        const float dist = 62.0 * exp2(float(far) * 0.66);  // .. 2.4 km
        const float2 uv = f.xy + (at + way * dist) * f.zw;
        if (any(uv < 0.0) || any(uv > 1.0)) break;
        rise = max(rise, (tex4.SampleLevel(linearClamp, uv, 0).r - xa.x - y) / dist);
      }
      const float hill = atan(rise) / kPart;
      const float4 tA = between(0.0, hill, kA), tB = between(0.0, hill, kB);
      light += e.rgb * 0.6 * (dot(openA * tA, kAreaA) + dot(openB * tB, kAreaB));
      openA *= 1.0 - tA, openB *= 1.0 - tB;
    }
    const float4 sA = openA * kAreaA, sB = openB * kAreaB;
    const float level = dot(sA, kCosA) + dot(sB, kCosB);
    vis += float4(dot(sA, 1.0) + dot(sB, 1.0), 2.0 * level * way.x, 2.0 * (dot(sA, kSinA) + dot(sB, kSinB)), 2.0 * level * way.y);
  }
  out0[id] = vis * (weight / float(kWays));
  out1[id] = float4(light / float(kWays), 1.0) * weight;
}

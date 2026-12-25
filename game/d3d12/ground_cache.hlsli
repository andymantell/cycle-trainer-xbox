// The land's surface kept from frame to frame (Renderer::keepGround;
// core/ground_cache.h gGroundCache). Most of what world_ps works out for a
// pixel of land, its photos, how they blend, the trail's wear and the
// woodland floor, comes out the same every frame. So it is drawn once, from
// straight above, into square maps centred on the camera (kGroundRings of
// them, each kGroundStep times as wide as the one inside it, its texels as
// much bigger, and centred some way ahead, where the camera looks), and the
// lit pass reads it from there. As the camera moves only the strips it
// comes up to are drawn (ground_ps); a map's texels stay where they are,
// each standing for the ground at its place modulo the map's width.
#ifndef GROUND_CACHE_HLSLI
#define GROUND_CACHE_HLSLI
static const int kGroundRings = 8;         // (core/ground_cache.h, as the next)
static const float kGroundTexels = 1536.0;
static const float kGroundStep = 1.7;
// How level the ground must be: steeper, a map from above is too stretched.
static const float kGroundLevel = 0.6;
// colour (linear as read), and in alpha 0 where nothing is drawn, else the
// occlusion from kGroundAo up; the normal's x and z (halved, from 0.5), the
// roughness, the surface's height; and how much of it is the trail's bare
// earth, and that or the woodland floor. (Not the floor by itself: where
// they meet, half of each left some of the land between showing, an outline.)
Texture2DArray groundCol : register(t20);
Texture2DArray groundBump : register(t21);
Texture2DArray<float2> groundOver : register(t22);
static const float kGroundAo = 0.25;

// The land at `world` as kept, if it is: the finest map that is fine enough
// for this pixel (as aniso picks a mip) and holds the place, passing from
// one map to the next by a dither the antialiasing blends.
bool keptGround(float3 world, float3 geomN, Grads g, float2 pixel, inout Surface s, out float bare, out float floorK) {
  bare = floorK = 0.0;
  bool kept = false;
  [branch] if (geomN.y > kGroundLevel) {
    const float2 dx = g.dx.xz, dy = g.dy.xz;
    // (A pixel's footprint on the map: how long, and how wide. The sampler
    // reads up to 8 times along it.)
    const float across = max(max(length(dx), length(dy)), 1e-5);
    const float narrow = abs(dx.x * dy.y - dx.y * dy.x) / across;
    const float2 q = pixel + 5.588238 * lightLook.w;
    const float d = frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
    int k = clamp(int(floor(log2(max(narrow, across * 0.125) * 0.7 / groundAt.x) / log2(kGroundStep) + d)), 0, kGroundRings - 1);
    float span = 0.0;
    [loop] for (; k < kGroundRings; k++) {
      span = groundAt.x * kGroundTexels * pow(kGroundStep, float(k));
      const float4 r = groundRing[k];
      const float2 in_ = min(world.xz - r.xy, r.zw - world.xz);
      if (min(in_.x, in_.y) > across * 0.6 + span * (2.0 / kGroundTexels + 0.04 * d)) break;
    }
    [branch] if (k < kGroundRings) {
      const float3 at = float3(world.xz / span, k);
      const float2 gx = dx / span, gy = dy / span;
      const float4 c = groundCol.SampleGrad(aniso, at, gx, gy);
      [branch] if (c.a > kGroundAo - 0.01) {
        const float4 b = groundBump.SampleGrad(aniso, at, gx, gy);
        const float2 over = groundOver.SampleGrad(aniso, at, gx, gy);
        const float2 nxz = b.xy * (255.0 / 127.0) - 1.0;
        s.albedo = c.rgb;
        s.ao = saturate((c.a - kGroundAo) / (1.0 - kGroundAo));
        s.n = normalize(float3(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.01)), nxz.y));
        s.rough = b.z;
        s.height = b.w;
        bare = over.x;
        floorK = saturate(1.0 - (1.0 - over.y) / max(1.0 - over.x, 0.004));
        kept = true;
      }
    }
  }
  return kept;
}
#endif

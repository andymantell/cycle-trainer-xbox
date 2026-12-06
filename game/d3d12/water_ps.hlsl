// Lakes, the sea and streams, drawn after the rest of the scene
// (renderer.cpp, the water pass), so the water can show what's under it.
// sceneBelow and auxBelow are copies of the scene's light and of its aux
// target (w: the distance from the camera) as they were before the water.
//
// - The surface: ripples from a few octaves of noise. Where the water runs
//   (a stream: its texture coordinates are the current, m/s, x and z) two
//   copies of the ripples slide downstream and fade into each other in
//   turn, so they move with it without stretching (the "flow map" way).
// - Under it: the bed, bent a little by the ripples, fading with the path
//   through the water into the water's own colour (Beer-Lambert, red
//   going first), so shallows are clear and the deep is dark.
// - On it: the sky reflected by Fresnel, the sun's glint, and foam where
//   it is very shallow (along the banks, round rocks) and where it runs fast.
#define WATER_PASS 1
#include "world_ps.hlsl"

Texture2D sceneBelow : register(t8);
Texture2D auxBelow : register(t9);

// The ripples' height, about 0..1.
float rippleHeight(float2 p) {
  return noise2(p * 0.9) * 0.5 + noise2(p * 2.3 + 17.0) * 0.32 + noise2(p * 5.3 + 41.0) * 0.18;
}

// The height where the ripples have been carried by the current (plus a
// light breeze across still water), blended between two phases.
float flowingHeight(float2 p, float2 flow, float t) {
  const float period = 1.6;
  float2 drift = flow + float2(0.18, 0.07);
  float ph0 = frac(t / period), ph1 = frac(t / period + 0.5);
  float w0 = 1.0 - abs(1.0 - 2.0 * ph0);
  float h0 = rippleHeight(p - drift * ph0 * period);
  float h1 = rippleHeight(p - drift * ph1 * period + float2(0.37, 0.61));
  return h0 * w0 + h1 * (1.0 - w0);
}

// The scene the reflected ray r from p meets, marched in steps that grow
// with distance and checked against each pixel's distance from the camera
// (auxBelow.w); then halved down onto the surface it crossed. Where the ray
// leaves the screen, or finds nothing, the sky (fallback) shows, faded in
// at the screen's edges so the reflection never ends in a line.
float3 reflectedScene(float3 p, float3 r, float dist, float2 size, float3 fallback) {
  float t = 0.3, step = 0.35 + dist * 0.01;
  float prevT = 0.0;
  [loop] for (int k = 0; k < 28; k++) {
    float3 q = p + r * t;
    float4 c = mul(viewProj, float4(q, 1.0));
    if (c.w <= 0.0) break;
    float2 uv = float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    if (any(uv < 0.0) || any(uv > 1.0)) break;
    float scene = auxBelow.SampleLevel(pointClamp, uv, 0).w;
    float qd = length(q - camPos);
    // Crossed behind what's drawn there: a hit, unless that is something
    // standing in front of the water itself (then it can't be reflected).
    if (qd > scene + 0.05 && scene > dist - 0.5 && qd < scene + 4.0 + step * 2.0) {
      // Halve back to where it crossed.
      float a = prevT, b = t;
      [unroll] for (int h = 0; h < 4; h++) {
        float m = 0.5 * (a + b);
        float3 qm = p + r * m;
        float4 cm = mul(viewProj, float4(qm, 1.0));
        float2 um = float2(cm.x / cm.w * 0.5 + 0.5, 0.5 - cm.y / cm.w * 0.5);
        if (length(qm - camPos) > auxBelow.SampleLevel(pointClamp, um, 0).w) b = m, uv = um;
        else a = m;
      }
      float2 e = min(uv, 1.0 - uv);
      float edge = smoothstep(0.0, 0.08, min(e.x, e.y));
      float far = 1.0 - smoothstep(0.6, 1.0, float(k) / 28.0);
      return lerp(fallback, sceneBelow.SampleLevel(pointClamp, uv, 0).rgb, edge * far);
    }
    prevT = t;
    t += step;
    step *= 1.18;
  }
  return fallback;
}

struct WOut {
  float4 col : SV_Target0;
  float4 aux : SV_Target1;
};

WOut main(VOut i) {
  WOut o;
  float3 toCam = camPos - i.world;
  const float dist = length(toCam);
  const float3 v = toCam / dist;
  // Something in front of the water here: leave the scene as it is.
  float2 size;
  sceneBelow.GetDimensions(size.x, size.y);
  const float2 uv0 = i.pos.xy / size;
  const float behind = auxBelow.SampleLevel(pointClamp, uv0, 0).w;
  if (behind < dist - 0.02) discard;

  // Spray off a waterfall (Terrain::addFall: flow 60 m/s; its colour's red
  // how thick, 1 in the middle, 0 at the rim): drifting, billowing mist,
  // laid over what's behind it as a thin veil, thinning out where its
  // fans meet the ground or anything else (so no straight seams show)
  // and where they're seen edge on.
  // Steam (Terrain::addSteam) is the same, its flow's second number the
  // size of its billows in metres (spray's is 0: a metre), so a crater's
  // plume rolls in great slow clouds and a vent's in little quick puffs.
  [branch] if (i.uv.x > 40.0) {
    const float3 w = i.world / max(i.uv.y, 1.0);
    float billow = noise2(w.xz * 0.9 + float2(0.0, w.y * 0.7 - time * 1.4)) * 0.6 +
                   noise2(w.xz * 2.3 - float2(time * 0.6, w.y * 1.6 - time * 2.6)) * 0.4;
    float thick = saturate(i.col.r * i.col.r * (0.2 + 1.0 * billow));
    thick *= smoothstep(0.0, 1.2, behind - dist);
    float sunUpS = saturate(sunDir.y);
    float shS = shadow(i.world, float3(0, 1, 0), i.pos.xy);
    float3 mist = 0.8 * (sunColor * sunUpS * (0.4 + 0.6 * shS) + skyColor * 1.2);
    mist = lerp(mist, hazeColour(i.world), haze(i.world));
    // (Blended over whatever is there, the fall included: see the water
    // pipeline in renderer.cpp.)
    o.col = float4(max(mist, 0.0), thick * (i.uv.y > 0.0 ? 0.8 : 0.55));  // (steam is denser than spray)
    o.aux = float4(0, 0, 0, dist);
    return o;
  }

  // The surface's normal: the ripples, bigger where it runs fast, fading
  // out with distance (where they'd only shimmer) to the long swell.
  const float2 flow = i.uv;
  const float speed = length(flow);
  const float2 p = i.world.xz;
  const float e = 0.06;
  float h = flowingHeight(p, flow, time);
  float hx = flowingHeight(p + float2(e, 0), flow, time), hz = flowingHeight(p + float2(0, e), flow, time);
  float amp = (0.05 + 0.05 * min(speed, 3.0)) / (1.0 + dist * 0.03);
  float2 swell = float2(sin(p.x * 0.35 + time * 1.1) + sin(p.y * 0.5 - time * 0.8) * 0.6,
                        cos(p.y * 0.3 + time * 0.9) + cos((p.x + p.y) * 0.45 + time * 1.3) * 0.5) * 0.025;
  float3 n = normalize(float3(-(hx - h) / e * amp + swell.x, 1.0, -(hz - h) / e * amp + swell.y));

  // Under the water: the bed, bent by the ripples (unless what's there
  // instead is in front of the water), dimmed and tinted by the path
  // through it. The water's own colour is the biome's.
  const float thick = max(behind - dist, 0.0);
  const float depth = thick * max(v.y, 0.08);  // about how deep, straight down
  float2 uvR = uv0 + n.xz * min(depth, 1.5) * 0.03;
  float behindR = auxBelow.SampleLevel(pointClamp, uvR, 0).w;
  if (behindR < dist) {
    uvR = uv0;
    behindR = behind;
  }
  const float3 bed = sceneBelow.SampleLevel(pointClamp, uvR, 0).rgb;
  const float path = min(max(behindR - dist, 0.0), 400.0);
  const float3 tint = toLinear(i.col.rgb);
  const float3 sigma = float3(0.42, 0.10, 0.07) + (1.0 - tint) * 0.12;  // per metre: red goes first
  const float3 through = exp(-sigma * path);
  const float sunUp = saturate(sunDir.y);
  const float3 deep = tint * (sunColor * sunUp * 0.12 + skyColor * 0.35);
  float3 under = bed * through + deep * (1.0 - through);

  // On the water: the sky it reflects, and the sun's glint.
  float3 r = reflect(-v, n);
  r = normalize(float3(r.x, max(r.y, 0.02), r.z));
  float3 sky = night > 0.5 ? untoned(toLinear(fogColor)) : skyLut.SampleLevel(aniso, lutUv(r, sunAz), 0).rgb * skyScale;
  // What else it reflects: the banks, trees, rocks and riders, found in the
  // scene drawn so far (screen-space reflection), else the sky.
  // (Marched along a calmer normal: the ripples' own would scatter it into specks.)
  float3 nCalm = normalize(lerp(n, float3(0, 1, 0), 0.7));
  float3 rCalm = reflect(-v, nCalm);
  rCalm = normalize(float3(rCalm.x, max(rCalm.y, 0.02), rCalm.z));
  sky = reflectedScene(i.world, rCalm, dist, size, sky);
  float F = 0.02 + 0.98 * pow(1.0 - saturate(dot(n, v)), 5.0);
  float sh = shadow(i.world, float3(0, 1, 0), i.pos.xy);
  float3 col = lerp(under, sky, F) + sunColor * sunSpecular(n, v, sunDir, 0.06) * sh;

  // Foam: broken patches a little way out from the edges, and white water
  // where it runs fast. Not a line traced round the shore: the land's
  // triangles make the shoreline straight-edged, so a solid band of foam
  // along it outlines them.
  float patches = flowingHeight(p * 2.7, flow * 2.7, time * 1.3);
  float shore = (1.0 - smoothstep(0.03, 0.22, depth)) * smoothstep(0.0, 0.03, depth);
  float rush = smoothstep(1.2, 2.6, speed);
  float foam = saturate(shore * smoothstep(0.55, 0.75, patches) * 0.6 + rush * smoothstep(0.5, 0.75, patches));
  foam *= 1.0 - smoothstep(60.0, 150.0, dist);
  float3 foamLit = 0.85 * (sunColor * sunUp * sh + skyColor);
  col = lerp(col, foamLit, foam * 0.85);

  // Falling water (Terrain::addFall: flow over 3.4 m/s, 6.5 down its
  // middle): aerated white streaks pouring down, the rock dark and wet
  // through the gaps, thinning out to the ribbon's edges.
  [branch] if (speed > 3.4 && speed < 40.0) {
    float2 fd = flow / speed;
    float across = dot(p, float2(-fd.y, fd.x));
    float fall = i.world.y;
    // Streaks long down the fall and narrow across it, pouring downwards.
    // (Not too long: stretched any further they read as stripes painted
    // down a board, not water breaking up as it falls.)
    float s1 = noise2(float2(across * 3.4, fall * 0.24 + time * 1.3));
    float s2 = noise2(float2(across * 9.0 + 7.0, fall * 0.55 + time * 2.6));
    // Close to, finer threads and bubbles pouring faster through them.
    float s3 = noise2(float2(across * 29.0 + 3.0, fall * 0.45 + time * 3.1));
    float nearF = 1.0 - smoothstep(8.0, 30.0, dist);
    float white = saturate(0.6 + (s1 * 0.6 + s2 * 0.4 - 0.5) * 1.8 + (s3 - 0.5) * 1.4 * nearF);
    float core = smoothstep(3.6, 6.0, speed);
    // What it pours over, wet: darker and greyer than when dry.
    float3 dry = sceneBelow.SampleLevel(pointClamp, uv0, 0).rgb;
    float3 wetRock = lerp(dry, dot(dry, float3(0.3, 0.5, 0.2)), 0.3) * 0.55;
    float3 falling = lerp(wetRock * 0.8 + sky * 0.15, foamLit * 1.1, white);
    float cover = core * (0.55 + 0.45 * white) + (1.0 - core) * white * 0.5;
    col = lerp(wetRock, falling, cover);
    col = lerp(col, hazeColour(i.world), haze(i.world));
    o.col = float4(max(col, 0.0), 1.0);
    o.aux = float4(0, 0, 0, dist);
    return o;
  }

  // At the very edge the water thins to nothing: the wet bank shows
  // through, darkened, over a wandering few centimetres, so the shoreline
  // reads as water lapping on the land, not the edge of a sheet.
  float lap = 0.06 + 0.1 * noise2(p * 1.3 + float2(time * 0.05, 0.0));
  float edge = smoothstep(0.0, lap, depth);
  col = lerp(sceneBelow.SampleLevel(pointClamp, uv0, 0).rgb * 0.72, col, edge);

  col = lerp(col, hazeColour(i.world), haze(i.world));
  o.col = float4(max(col, 0.0), 1.0);
  o.aux = float4(0, 0, 0, dist);
  return o;
}

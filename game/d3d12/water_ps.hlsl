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
#include "mirror.hlsli"  // (sceneBelow, auxBelow; mirrored)
#include "open_water.hlsli"
#include "stream_water.hlsli"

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

// The sun through the ripples, drawn together on the bed into a net of
// bright lines: the seams between cells that sway about, in bent
// coordinates. About 0.3 on average, 1 on a line; sharp: how fine they are.
float sunNet(float2 p, float t, float sharp) {
  p += float2(sin(p.y * 2.1 + t), sin(p.x * 1.9 - t)) * 0.18 + float2(sin(p.y * 4.7 - t * 1.3), sin(p.x * 5.1 + t * 0.9)) * 0.1;
  const float2 cell = floor(p), f = p - cell;
  float d1 = 9.0, d2 = 9.0;
  [loop] for (uint k = 0; k < 9; k++) {
    const float2 o = float2(float(k % 3), float(k / 3)) - 1.0;
    const float2 turn = 6.2831853 * float2(hash21(cell + o), hash21(cell + o + 31.7));
    const float2 to = o + 0.5 + 0.42 * sin(float2(t, t * 1.1) + turn) - f;
    const float d = dot(to, to);
    d2 = min(d2, max(d1, d));
    d1 = min(d1, d);
  }
  return exp(-sharp * (sqrt(d2) - sqrt(d1)));
}
// How much more or less sun lands on the bed at p, depth metres down (1:
// as much as on dry land). The net slides with the current: two of them
// taking turns, as flowingHeight's ripples do.
float bedSun(float2 p, float2 flow, float depth, float t) {
  // (A short way each: the current swerves round the stones, and over 2.4 s
  // it drew the net out into long swirls about them, CI 112ec2af.)
  const float period = 1.0;
  const float ph0 = frac(t / period), ph1 = frac(t / period + 0.5);
  const float w0 = 1.0 - abs(1.0 - 2.0 * ph0);
  // (Finest some 30 cm down, where the ripples focus; softer deeper. The net's
  // own size stays the same: p is thousands of metres from the origin, so
  // with a size that followed the depth its slightest change slid the net
  // by whole cells, and fringes like fingerprints covered the bed.)
  const float sharp = 6.5 / (1.0 + 1.2 * abs(depth - 0.3)), size = 2.4;
  const float n = sunNet((p - flow * (ph0 - 0.5) * period) * size, t * 1.3, sharp) * w0 +
                  sunNet((p - flow * (ph1 - 0.5) * period + float2(3.7, 6.1)) * size * 1.15, t * 1.3, sharp) * (1.0 - w0);
  // (Not one even wire: bright where it gathers, all but gone elsewhere.)
  const float gather = 0.35 + 1.3 * smoothstep(0.2, 0.8, noise2(p * 1.7 + float2(t * 0.35, -t * 0.27)));
  // (Two nets halfway through their turn are paler together than one alone:
  // made up for, or the whole bed would pulse twice a second.)
  const float strong = 2.2 / sqrt(w0 * w0 + (1.0 - w0) * (1.0 - w0));
  return 1.0 + (n - 0.34) * strong * gather * smoothstep(0.02, 0.12, depth) * exp(-depth * 0.7);
}
// (As before mirror.hlsli, with Frame.mirrors.x 0: the probe's "as before".)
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
  shaftAt = shadowDither(i.pos.xy);
  float keepAir;  // (throughAir's; the water's aux has no shade light to keep)
  float3 toCam = camPos - i.world;
  const float dist = length(toCam);
  const float3 v = toCam / dist;
  // Something in front of the water here: leave the scene as it is.
  float2 size;
  sceneBelow.GetDimensions(size.x, size.y);
  const float2 uv0 = i.pos.xy / size;
  const float behind = auxBelow.SampleLevel(pointClamp, uv0, 0).w;
  if (behind < dist - 0.02) discard;
  // Where the streams near the rider are worked out (core/stream_sim.h),
  // their own surface (its normal's y from 2 up) keeps to its square and
  // the land's painted ones (a normal pointing down) are left out of it.
  // Either side of them in turn (renderer.cpp): the rest of the land's
  // water before, which is mostly beyond them, and what a fall throws up
  // (flow 45 m/s and over) after.
  const bool worked = lodFade.w > 1.5 && lodFade.w < 2.5;
  [branch] if (lodFade.w > 0.5) {
    if (!worked && (i.uv.x > 45.0) != (lodFade.w > 2.5)) discard;
    // (The wide rivers have a square of their own, and normals of -2: put
    // where nothing else in this pass looks, renderer.cpp.)
    const bool river = !worked && i.nrm.y < -1.5;
    const float3 square = river ? float3(smoothShade, ghost, drawPad) : lodFade.xyz;
    const bool inside = max(abs(i.world.x - square.x), abs(i.world.z - square.y)) < square.z;
    if (worked ? !inside : (inside && i.nrm.y < -0.5)) discard;
  }

  // Splash where a fall lands (Terrain::addFall: flow 50 m/s; the second
  // coordinate metres along the fan; red how thick, green the height over
  // the landing, a third of a metre a step): droplets thrown up and falling
  // back, a particle each in its own column along the fan, on its own
  // clock, drawn as a short streak the way it moves; and a froth of white
  // churned up just over the water.
  [branch] if (i.uv.x > 45.0 && i.uv.x < 55.0) {
    const float alongF = i.uv.y, up = i.col.g * 3.0, most = i.col.r;
    float drops = 0.0;
    [unroll] for (int k = 0; k < 3; k++) {
      const float cw = 0.09 + 0.04 * k;
      const float cu = floor(alongF / cw + k * 0.37 + i.col.b * 5.0);
      const float r1 = hash21(float2(cu, 3.1 + k)), r2 = hash21(float2(cu, 7.7 + k)), r3 = hash21(float2(cu, 12.9 + k));
      const float life = 0.7 + 0.7 * r1;
      const float f = frac(time / life + r2 * 7.0);
      const float peak = (0.3 + 1.6 * r3 * r3) * (0.4 + 0.6 * most);
      const float y = peak * 4.0 * f * (1.0 - f);
      const float vy = peak * 4.0 * (1.0 - 2.0 * f) / life;  // how fast it moves (m/s)
      const float du = (frac(alongF / cw + k * 0.37 + i.col.b * 5.0) - 0.5) * cw;
      const float rad = 0.018 + 0.016 * r1 + dist * 0.0012;  // (never under about a pixel)
      const float streak = rad + abs(vy) * 0.02;
      const float2 d2 = float2(du / rad, (up - y) / streak);
      drops += smoothstep(1.0, 0.3, length(d2)) * smoothstep(0.0, 0.15, f) * (1.0 - smoothstep(0.9, 1.0, f));
    }
    float froth = (1.0 - smoothstep(0.05, 0.45 + 0.4 * noise2(float2(alongF * 3.0, time * 2.2)), up)) * most;
    froth *= smoothstep(0.35, 0.7, noise2(float2(alongF * 6.0 + time * 0.7, up * 5.0 - time * 3.0)));
    const float sunUpD = saturate(sunDir.y);
    const float shD = shadow(i.world, float3(0, 1, 0), i.pos.xy);
    const float3 white = 0.95 * (sunColor * sunUpD * (0.35 + 0.65 * shD) + skyColor * 1.1);
    float a = saturate(drops * 0.9 + froth * 0.85) * smoothstep(0.0, 0.6, behind - dist);
    a *= 1.0 - smoothstep(25.0, 60.0, dist);  // (too fine to see further off: the mist carries it)
    o.col = float4(max(throughAir(white, i.world, keepAir), 0.0), a);
    o.aux = float4(0, 0, 0, dist);
    return o;
  }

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
    mist = throughAir(mist, i.world, keepAir);
    // (Blended over whatever is there, the fall included: see the water
    // pipeline in renderer.cpp.)
    o.col = float4(max(mist, 0.0), thick * (i.uv.y > 0.0 ? 0.8 : 0.55));  // (steam is denser than spray)
    o.aux = float4(0, 0, 0, dist);
    return o;
  }

  // A puddle in a trail's mud (core/mud.h kPuddleMark: 30): still, a few
  // centimetres deep and thick with mud, so only its very edge shows the
  // ground under it; no foam.
  const bool puddle = abs(i.uv.x - 30.0) < 0.5;
  // The surface's normal: the ripples, bigger where it runs fast, fading
  // out with distance (where they'd only shimmer) to the long swell.
  const float2 flow = puddle ? float2(0.0, 0.0) : i.uv;
  const float speed = length(flow);
  const float2 p = i.world.xz;
  const float e = 0.06;
  float h = flowingHeight(p, flow, time);
  float hx = flowingHeight(p + float2(e, 0), flow, time), hz = flowingHeight(p + float2(0, e), flow, time);
  float amp = (0.05 + 0.05 * min(speed, 3.0)) / (1.0 + dist * 0.03) * (puddle ? 0.15 : 1.0);
  float2 swell = float2(sin(p.x * 0.35 + time * 1.1) + sin(p.y * 0.5 - time * 0.8) * 0.6,
                        cos(p.y * 0.3 + time * 0.9) + cos((p.x + p.y) * 0.45 + time * 1.3) * 0.5) * (puddle ? 0.004 : 0.025);
  float3 n = normalize(float3(-(hx - h) / e * amp + swell.x, 1.0, -(hz - h) / e * amp + swell.y));
  // Open water (a lake, the sea: Frame.mirrors.y, how choppy, 0 as
  // before): wind waves, trains of 9 m down to a metre from about the
  // wind's way, gustier in patches (cat's paws) that drift; not a mirror
  // (2026-12-22 review: the sea showed the clouds as sharp as the sky).
  // Each train fades as it gets too fine for the pixels; the slope it
  // took with it roughens the reflection instead (below).
  float rough = 0.0;
  // The lakes' and the sea's own sheet, as real water (open_water.hlsli;
  // Frame.mirrors.w). Its normals aren't: core/water_sheet.h.
  const float shoreM = i.nrm.x, open = worked ? 0.0 : i.nrm.y, beach = i.nrm.z;
  const bool real = mirrors.w > 0.5 && open > 0.01 && !puddle && speed < 0.4;
  const float peat = saturate(mirrors.w - 1.0);
  const float2 gx = ddx(p), gz = ddy(p);
  float lost = 0.0, lift = 0.0, wind = 0.0;
  float2 pw = p;  // (as the waves lie, below)
  // A stream worked out: the surface's own tilt, and its ripples.
  [branch] if (worked) {
    const float2 rip = streamSlope(p, flow, time, dist);
    n = normalize(float3(-i.nrm.x - rip.x, 1.0, -i.nrm.z - rip.y));
  }
  Surf surf;
  surf.foam = 0.0, surf.face = 0.0, surf.draw = 0.0;
  [branch] if (real) {
    // The sea's always got a wind on it; a lake is glass in the lanes
    // between the gusts, a pond hardly ruffled. (mirrors.y: the biome's
    // wind and the weather's.)
    // The waves run with the one wind: open_water.hlsli has them going 0.6
    // radians round from x, so they are worked out turned from there to its
    // way (along.x, .y the turn's cosine and sine).
    const float2 was = float2(0.825336, 0.564642);
    const float2 along = oneWind() ? float2(dot(was, windNow.xy), was.x * windNow.y - was.y * windNow.x) : float2(1.0, 0.0);
    const float2x2 toWaves = float2x2(along.x, along.y, -along.y, along.x);
    pw = mul(toWaves, p);
    float patchy = windPatches(pw, time);
    float force = 1.0;
    // (The one wind: the cat's paws run with the gusts that come on over
    // the shore, and the lee of a hill lies glassy.)
    [branch] if (oneWind()) {
      const float lee = windShelter(p).x;
      patchy = saturate((0.4 * patchy + 0.95 * windGust(p, time) - 0.15) * min(lee, 1.2));
      force = clamp(0.4 + 0.1 * windNow.z * lee, 0.4, 1.4);
    }
    wind = force * mirrors.y * lerp(0.10 + 0.75 * open * patchy, 0.78 + 0.34 * patchy, smoothstep(0.6, 0.95, open));
    // (In a lee: calmer close under the shore, but on a beach.)
    wind *= lerp(smoothstep(-2.0, 30.0 * open + 2.0, shoreM) * 0.65 + 0.35, 1.0, smoothstep(0.6, 0.95, open));
    Waves w = openWaves(pw, mul(toWaves, gx), mul(toWaves, gz), time, wind, lerp(1.2, 26.0, saturate(open * 1.2)));
    w.slope = mul(w.slope, toWaves);  // (and back)
    const float near = 1.0 / (1.0 + dist * 0.05);  // (the finest ripples: the noise's, close by)
    n = normalize(float3(-(hx - h) / e * 0.05 * near * saturate(wind + 0.15) - w.slope.x, 1.0, -(hz - h) / e * 0.05 * near * saturate(wind + 0.15) - w.slope.y));
    lost = w.lost, lift = w.lift;
    surf = surfAt(p, shoreM, open, beach, time, wind);
  }
  [branch] if (!real && !worked && mirrors.y > 0.0 && !puddle && speed < 0.4) {
    const float pixelM = max(length(ddx(i.world)), length(ddy(i.world)));
    const float gust = 0.55 + 0.9 * noise2(p * 0.012 + float2(time * 0.02, time * 0.013));
    const float chop = mirrors.y * (1.0 - smoothstep(0.1, 0.4, speed)) * gust;
    float2 slope = float2(0.0, 0.0);
    float lost = 0.0;
    [unroll] for (int k = 0; k < 4; k++) {
      const float lambda = 9.0 * pow(0.5, float(k));
      const float kw = 6.2831853 / lambda;
      const float ang = 0.6 + 0.55 * float(k) * (k % 2 == 0 ? 1.0 : -1.0);
      const float2 dirW = float2(cos(ang), sin(ang));
      const float keep = 1.0 - smoothstep(0.12, 0.35, pixelM / lambda);
      // (The phase wanders a little, so no train runs ruler-straight.)
      const float phase = dot(dirW, p) * kw - sqrt(9.81 * kw) * time + noise2(p * (0.04 * kw) + float(k) * 7.3) * 4.0;
      const float s = 0.085 * (1.0 - 0.12 * float(k));
      slope += dirW * cos(phase) * s * keep;
      lost += (1.0 - keep) * s * s * 0.5;
    }
    n = normalize(n + float3(-slope.x, 0.0, -slope.y) * chop);
    rough = (sqrt(lost) + 0.03) * chop;
  }
  // Rain on a puddle: rings spreading where the drops land (world_ps rainRings).
  [branch] if (puddle && weather.z > 0.0 && dist < 60.0) {
    float2 tilt = rainRings(p, time) * weather.z * (1.0 - smoothstep(25.0, 60.0, dist));
    n = normalize(n + float3(tilt.x, 0.0, tilt.y) * 0.5);
  }
  // Rain on it: rings from the drops, near the camera.
  [branch] if (weather.z > 0.0 && dist < 70.0) {
    float2 tilt = rainRings(p, time) * weather.z * (1.0 - smoothstep(30.0, 70.0, dist));
    n = normalize(n + float3(tilt.x, 0.0, tilt.y) * 0.35);
  }

  // Under the water: the bed, bent by the ripples (unless what's there
  // instead is in front of the water), dimmed and tinted by the path
  // through it. The water's own colour is the biome's.
  const float thick = max(behind - dist, 0.0);
  const float depth = thick * max(v.y, 0.08) - surf.draw;  // about how deep, straight down (less where a wave has drawn back)
  float2 uvR = uv0 + n.xz * (worked ? streamBend(depth, dist) : min(depth, 1.5) * 0.03);
  float behindR = auxBelow.SampleLevel(pointClamp, uvR, 0).w;
  if (behindR < dist) {
    uvR = uv0;
    behindR = behind;
  }
  const float sh = shadow(i.world, float3(0, 1, 0), i.pos.xy);
  float3 bed = sceneBelow.SampleLevel(pointClamp, uvR, 0).rgb;
  // (Shallow, sunlit and near enough to see; the sun's share of the bed's light.)
  [branch] if (frontRain.y > 0.0 && !puddle && depth > 0.02 && depth < 3.0 && dist < 45.0 && sh > 0.02 && night < 0.5) {
    const float sunK = dot(sunColor, 1.0) * saturate(sunDir.y), share = sunK / (sunK + dot(skyColor, 1.0) + 1e-4);
    const float2 at = i.world.xz - v.xz * max(behindR - dist, 0.0);
    bed *= max(1.0 + (bedSun(at, flow, depth, time) - 1.0) * share * sh * frontRain.y * (1.0 - smoothstep(25.0, 45.0, dist)), 0.3);
  }
  const float path = min(max(behindR - dist, 0.0), 400.0);
  const float3 tint = toLinear(i.col.rgb);
  // (Per metre: red goes first. A puddle's muddy water: a few centimetres hide the bottom.)
  float3 sigma = puddle ? float3(45.0, 55.0, 70.0) : float3(0.42, 0.10, 0.07) + (1.0 - tint) * 0.12;
  float3 deepTint = tint;
  [branch] if (real) waterBody(tint, open, peat, sigma, deepTint);
  const float3 through = exp(-sigma * path);
  const float sunUp = saturate(sunDir.y);
  const float3 deep = deepTint * (sunColor * sunUp * 0.12 + skyColor * 0.35);
  float3 under = bed * through + deep * (1.0 - through);
  const float air = worked ? streamAir(p, speed) : 0.0;
  // (The painted rest of the stream, past the worked-out square, is the
  // same water: no change of colour where the two meet.)
  const bool burn = worked || (lodFade.w > 0.5 && i.nrm.y < -0.5 && speed < 3.4);
  [branch] if (burn) under = streamBody(bed, deep, path, peat, air, 0.85 * (sunColor * sunUp + skyColor));
  // (The sun coming through a wave's crest, and the clear green front of
  // one about to break.)
  [branch] if (real) under *= 1.0 + 0.35 * clamp(lift, -0.6, 1.0) * saturate(wind);

  // On the water: the sky it reflects, and the sun's glint.
  float3 r = reflect(-v, n);
  r = normalize(float3(r.x, max(r.y, 0.02), r.z));
  float3 sky = night > 0.5 ? untoneCurve(toLinear(fogColor), lightLook.y) : skyLut.SampleLevel(aniso, lutUv(r, sunAz), 0).rgb * skyScale;
  // What else it reflects: the banks, trees, rocks and riders, found in the
  // scene drawn so far (screen-space reflection), else the sky.
  // (Marched along a calmer normal: the ripples' own would scatter it into specks.)
  // (On open water the waves are big enough to read: calmed less. A
  // per-pixel jitter for the far waves' roughness was tried and left a
  // grain of dots in the Xbox stills, 6066b79: the far roughness dims the
  // mirror instead, below.)
  float3 nCalm = normalize(lerp(n, float3(0, 1, 0), worked ? 0.25 : 0.7 - 0.4 * saturate(rough * 12.0)));
  float3 rCalm = reflect(-v, nCalm);
  rCalm = normalize(float3(rCalm.x, max(rCalm.y, 0.02), rCalm.z));
  // (A puddle lies on a path under trees and banks: where the reflected ray
  // finds nothing on screen, it's more likely leaves than open sky, so the
  // fallback is dimmer; and muddy water mirrors less than a clear lake.)
  // (mirror.hlsli: the scene, else the canopy overhead, else the sky with
  // its clouds. A puddle is still water: as good a mirror as a lake, the
  // mud only darkening what's under it.)
  float F;
  [branch] if (real) {
    // What its waves mirror: their near faces (nearFaces), so higher up the
    // sky than a flat sheet's; as sharp as it's smooth. Land and trees
    // across it, found on screen, smear away as it roughens; the clouds go
    // into the sky's own colour.
    const float3 nf = nearFaces(n, v, lost);
    float3 rf = reflect(-v, nf);
    rf = normalize(float3(rf.x, max(rf.y, 0.02), rf.z));
    const float sigma = sqrt(lost + 0.25 * dot(n.xz, n.xz));
    const float blur = saturate(sigma * 7.0);
    const float3 even = night > 0.5 ? sky : lerp(skyAlong(rf), skyColor * 1.05, 0.25 + 0.35 * weather.x);
    float3 back = even;
    const float jit = mirrorDither(i.pos.xy);
    [branch] if (blur < 0.99) {
      float3 sharp = mirrorSky(rf);
      [branch] if (open < 0.5) sharp = mirrorCanopy(i.world, rf, sharp, jit);
      back = lerp(sharp, even, blur);
    }
    // (Marched along a calmer way, or the ripples scatter it to specks.)
    const float3 rs = reflect(-v, normalize(lerp(nf, float3(0, 1, 0), 0.55)));
    const float4 hit = mirrorScene(i.world, normalize(float3(rs.x, max(rs.y, 0.02), rs.z)), dist, jit, 32);
    sky = lerp(back, hit.rgb, hit.a * (1.0 - 0.75 * blur));
    F = 0.02 + 0.98 * pow(1.0 - saturate(dot(nf, v)), 5.0);
    F *= 1.0 - 0.6 * surf.face;
    rough = sqrt(lost) * 1.2;
  } else if (mirrors.x > 0.5) {
    sky = mirrored(i.world, rCalm, dist, i.pos.xy);
    F = 0.02 + 0.98 * pow(1.0 - saturate(dot(n, v)), 5.0);
    // (Rough water far off: the mirror's detail lost into the sky's own
    // colour there, as the many small facets average it.)
    sky = lerp(sky, skyLut.SampleLevel(aniso, lutUv(normalize(float3(r.x, max(r.y, 0.05), r.z)), sunAz), 0).rgb * skyScale, saturate(rough * 6.0) * 0.6 * (night > 0.5 ? 0.0 : 1.0));
  } else {
    sky = reflectedScene(i.world, rCalm, dist, size, puddle ? sky * 0.4 : sky);
    F = (0.02 + 0.98 * pow(1.0 - saturate(dot(n, v)), 5.0)) * (puddle ? 0.7 : 1.0);
  }
  float3 col = lerp(under, sky, F) + sunColor * sunSpecular(n, v, sunDir, 0.06 + rough) * sh;

  // Foam: broken patches a little way out from the edges, and white water
  // where it runs fast. Not a line traced round the shore: the land's
  // triangles make the shoreline straight-edged, so a solid band of foam
  // along it outlines them.
  float patches = flowingHeight(p * 2.7, flow * 2.7, time * 1.3);
  float shore = (1.0 - smoothstep(0.03, 0.22, depth)) * smoothstep(0.0, 0.03, depth);
  // Where it runs (and below a fall, where it's churned), foam in streaks
  // drawn out along the current and carried off with it, thinning as the
  // water slows: not blobs stamped on a flat sheet.
  float rush = smoothstep(0.6, 2.6, speed);
  // (Streaks drawn out by averaging the noise back along the current a
  // little way, not by turning the world's coordinates to the current:
  // turned, metres out from the origin, a slight bend in the current
  // shears the pattern into blocks.)
  float2 fdir = speed > 1e-3 ? flow / speed : float2(1, 0);
  float streaks = 0.0;
  [branch] if (rush > 0.0) {
    const float period = 1.6;
    const float ph0 = frac(time / period), ph1 = frac(time / period + 0.5);
    const float w0 = 1.0 - abs(1.0 - 2.0 * ph0);
    float s0 = 0.0, s1 = 0.0;
    [unroll] for (int k = 0; k < 4; k++) {
      const float2 back = fdir * (0.3 * k);
      s0 += noise2((p - flow * ph0 * period - back) * 3.0) + noise2((p - flow * ph0 * period - back) * 7.0 + 5.0) * 0.5;
      s1 += noise2((p - flow * ph1 * period - back + float2(0.37, 0.61)) * 3.0) + noise2((p - flow * ph1 * period - back) * 7.0 + 9.0) * 0.5;
    }
    streaks = saturate(((s0 * w0 + s1 * (1.0 - w0)) / 6.0 - 0.5) * 2.2 + 0.5);
  }
  float foam = saturate(shore * smoothstep(0.55, 0.85, patches) * 0.5 +
                        rush * smoothstep(0.6, 0.9, streaks) * 0.8);
  foam *= (1.0 - smoothstep(60.0, 150.0, dist)) * (puddle ? 0.0 : 1.0);
  [branch] if (real) {
    // (Seen from far off, or low, the lace runs together into a paler white.)
    foam = saturate(foam * 0.4 + surf.foam + whiteHorses(pw, lift, time, wind, open) * (1.0 - smoothstep(500.0, 1500.0, dist)));
  }
  [branch] if (worked) foam = streamFroth(p, flow, saturate(i.nrm.y - 2.0 + 1.1 * air), time, dist) * (1.0 - smoothstep(60.0, 150.0, dist));
  float3 foamLit = 0.85 * (sunColor * sunUp * sh + skyColor);
  [branch] if (real) foamLit *= 0.72 + 0.4 * noise2(p * 3.1 + time * 0.1);  // (froth, not paint)
  col = lerp(col, foamLit, foam * 0.85);

  // Falling water (Terrain::addFall: flow over 3.4 m/s, 6.5 down its
  // middle; the colour says where in its strand: red 0 at the edges and
  // top, 1 in the middle; green how far above the pool; blue which strand).
  // Not a sheet painted with stripes: aerated white threads pouring down,
  // breaking apart so the wet rock shows between them, ragged at the
  // strand's edges, and turning to churning white where they hit the pool
  // and melting into it, with no line where they stop.
  [branch] if (speed > 3.4 && speed < 40.0 && !worked) {
    float2 fd = flow / speed;
    const float seed = i.col.b * 31.0;
    float across = dot(p, float2(-fd.y, fd.x)) + seed;
    float fall = i.world.y;
    // Threads, long down the fall and narrow across it, pouring downwards.
    float s1 = noise2(float2(across * 3.4, fall * 0.3 + time * 1.5));
    float s2 = noise2(float2(across * 9.0 + 7.0, fall * 0.7 + time * 2.8));
    float s3 = noise2(float2(across * 26.0 + 3.0, fall * 0.9 + time * 3.6));
    float nearF = 1.0 - smoothstep(8.0, 30.0, dist);
    float body = s1 * 0.55 + s2 * 0.3 + (s3 - 0.5) * 0.3 * nearF + 0.15;
    // Thin to ragged edges: the strand's middle (red) against the threads.
    float mid = i.col.r;
    float cover = smoothstep(0.42, 0.85, mid * 0.65 + body * 0.5 + (s3 - 0.5) * 0.35);
    // It breaks up as it falls: gaps open between threads (more in the thin
    // strands), and thin water is see-through, the wet rock showing.
    cover *= smoothstep(0.32, 0.5, body + 0.08 * mid);
    cover *= 0.6 + 0.4 * smoothstep(0.4, 0.9, mid);
    // At the foot, churning white, melting into the pool's foam.
    float above = i.col.g * 3.0;
    float churn = 1.0 - smoothstep(0.1, 1.3, above);
    cover *= smoothstep(0.0, 0.3, above + 0.15 * s2);
    float white = saturate(0.55 + (body - 0.5) * 1.6 + churn * 0.6);
    // Lit like foam: bright where the sun is on it, the threads' shadowed
    // sides a little blue-grey from the sky.
    float3 fallShade = foamLit * 0.8 + sky * 0.1;  // (white water: never a grey slide)
    float3 falling = lerp(fallShade, foamLit * 1.12, white);
    falling = throughAir(falling, i.world, keepAir);
    o.col = float4(max(falling, 0.0), saturate(cover) * smoothstep(0.0, 0.4, behind - dist + 0.3));
    o.aux = float4(0, 0, 0, dist);
    return o;
  }

  // At the very edge the water thins to nothing: the wet bank shows
  // through, darkened, over a wandering few centimetres, so the shoreline
  // reads as water lapping on the land, not the edge of a sheet.
  float lap = 0.06 + 0.1 * noise2(p * 1.3 + float2(time * 0.05, 0.0));
  float edge = smoothstep(0.0, lap, depth);
  col = lerp(sceneBelow.SampleLevel(pointClamp, uv0, 0).rgb * 0.72, col, edge);

  col = throughAir(col, i.world, keepAir);
  o.col = float4(max(col, 0.0), 1.0);
  o.aux = float4(0, 0, 0, dist);
  return o;
}

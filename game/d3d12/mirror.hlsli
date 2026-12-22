// What still water mirrors (water_ps for lakes, streams and the trail's
// mud puddles; reflect_ps for the rain's puddles on the land), after
// world_ps.hlsl's helpers. Three sources, best first:
//
// 1. The scene drawn so far (screen-space reflection): the reflected ray
//    is marched in steps that grow with distance, from a different offset
//    each pixel and frame (the antialiasing smooths the steps away), and
//    checked against each pixel's distance from the camera; then halved
//    down onto the surface it crossed. Trunks, banks, rocks, the rider.
// 2. Where it leaves the screen or finds nothing: the canopy overhead,
//    from the canopy map (renderer.cpp; what stands round the rider seen
//    from straight above), marched through the crowns' layer, broken into
//    clumps of leaves with sky between them, their undersides lit by the
//    sky and a little sun through them. Under trees a puddle shows the
//    wood over it, not a pale sky.
// 3. Beyond it, the sky: the one drawn on screen where the reflected
//    direction is in view (so the clouds and the sun are in it), else the
//    sky table's.
//
// sceneBelow and auxBelow: copies of the scene's light and its aux target
// (w: distance from the camera; kFarAux where there's only sky) before the
// water and the puddles.
Texture2D sceneBelow : register(t8);
Texture2D auxBelow : register(t9);

static const float kSkyAux = 60000.0;  // (renderer.cpp kFarAux is 65000: the sky)

float2 clipUv(float4 c) { return float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5); }

// Interleaved gradient noise, a different pattern each frame.
float mirrorDither(float2 px) {
  float2 q = px + frac(time * 7.13) * float2(47.0, 17.0);
  return frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
}

// The sky along r (unit, upwards): the drawn sky's pixel where r points
// on screen, faded to the table's towards the screen's edges.
float3 mirrorSky(float3 r) {
  float3 sky = night > 0.5 ? untoneCurve(toLinear(fogColor), lightLook.y) : skyAlong(r);
  float4 c = mul(viewProj, float4(r, 0.0));
  [branch] if (c.w > 1e-4) {
    float2 uv = clipUv(c);
    float2 e = min(uv, 1.0 - uv);
    [branch] if (min(e.x, e.y) > 0.0) {
      float k = smoothstep(0.0, 0.06, min(e.x, e.y));
      k *= step(kSkyAux, auxBelow.SampleLevel(pointClamp, uv, 0).w);
      sky = lerp(sky, sceneBelow.SampleLevel(pointClamp, uv, 0).rgb, k);
    }
  }
  return sky;
}

// The canopy along r from p in front of sky: the crowns' layer (their top
// from the canopy map, down about half-way to p), as thick as the map's
// cover says, in clumps a metre or two across.
float3 mirrorCanopy(float3 p, float3 r, float3 sky, float jit) {
  const float sunUp = saturate(sunDir.y) * (1.0 - 0.8 * weather.x);
  // Seen from below: the sky's light on the undersides, and the sun
  // coming through the leaves (they're thin).
  const float3 under = skyColor * 0.32 + sunColor * sunUp * 0.16;
  float3 col = 0;
  float keep = 1.0;
  float t = 0.6 + 0.8 * jit, dt = 1.2;
  const int steps = canopyAt.w > 0.0 ? 14 : 0;  // (no map: the sky)
  [loop] for (int k = 0; k < steps; k++) {
    float3 q = p + r * t;
    float2 uv = (q.xz - canopyAt.xy) * canopyAt.z;
    if (any(uv < 0.0) || any(uv > 1.0)) break;
    float top = canopyTop.SampleLevel(linearWrap, uv, 0);
    float into = top - q.y;            // how far below the tops
    float layer = max((top - p.y) * 0.55, 2.0);  // the crowns' depth here
    [branch] if (into > 0.0 && into < layer + 1.0) {
      float4 m = canopyMap.SampleLevel(linearWrap, uv, 0);
      float clump = noise2(q.xz * 0.55 + q.y * 0.21) * 0.65 + noise2(q.xz * 1.7 - q.y * 0.4 + 13.0) * 0.35;
      float dens = m.a * smoothstep(0.3, 0.62, clump) * smoothstep(0.0, 0.8, into) * 0.9;
      float a = 1.0 - exp(-dens * dt);
      float3 leaf = m.rgb / max(m.a, 1e-3);
      col += keep * a * leaf * under;
      keep *= 1.0 - a;
      if (keep < 0.03) break;
    }
    t += dt;
    dt *= 1.22;
  }
  return col + keep * sky;
}

// The scene the ray from p along r meets (rgb), and how sure (a: 0 none).
// dist: p's distance from the camera; jit 0..1; steps: how many (32 for a
// mirror; a rough wet surface, which blurs what it shows, does with fewer,
// longer ones).
float4 mirrorScene(float3 p, float3 r, float dist, float jit, int steps) {
  float step = (0.3 + dist * 0.008) * (steps < 32 ? 1.5 : 1.0);
  const float grow = steps < 32 ? 1.35 : 1.16;
  float t = 0.15 + step * jit, prevT = 0.0;
  [loop] for (int k = 0; k < steps; k++) {
    float3 q = p + r * t;
    float4 c = mul(viewProj, float4(q, 1.0));
    if (c.w <= 0.0) break;
    float2 uv = clipUv(c);
    if (any(uv < 0.0) || any(uv > 1.0)) break;
    float scene = auxBelow.SampleLevel(pointClamp, uv, 0).w;
    float qd = length(q - camPos);
    // Crossed behind what's drawn there: a hit, unless that is something
    // standing in front of the water itself (it can't be reflected), or
    // the ray passed well behind it (it went round it).
    if (qd > scene + 0.05 && scene > dist - 0.5 && qd < scene + 2.0 + step * 1.5) {
      float a = prevT, b = t;
      [unroll] for (int h = 0; h < 4; h++) {
        float mt = 0.5 * (a + b);
        float3 qm = p + r * mt;
        float2 um = clipUv(mul(viewProj, float4(qm, 1.0)));
        if (length(qm - camPos) > auxBelow.SampleLevel(pointClamp, um, 0).w) b = mt, uv = um;
        else a = mt;
      }
      float2 e = min(uv, 1.0 - uv);
      float edge = smoothstep(0.0, 0.07, min(e.x, e.y));
      float far = 1.0 - smoothstep(0.7, 1.0, float(k) / float(steps));
      return float4(sceneBelow.SampleLevel(pointClamp, uv, 0).rgb, edge * far);
    }
    prevT = t;
    t += step;
    step *= grow;
  }
  return 0;
}

// All three: what the still surface at p (distance dist) mirrors along r.
// px: the pixel, for the dither.
float3 mirrored(float3 p, float3 r, float dist, float2 px) {
  r = normalize(float3(r.x, max(r.y, 0.02), r.z));
  const float jit = mirrorDither(px);
  float4 hit = mirrorScene(p, r, dist, jit, 32);
  // (Behind a sure hit nothing else shows: skip the rest.)
  float3 back = hit.rgb;
  [branch] if (hit.a < 0.995) back = mirrorCanopy(p, r, mirrorSky(r), jit);
  return lerp(back, hit.rgb, hit.a);
}

// The same for a rough wet surface (wet rock, mud, tarmac): each pixel and
// frame one ray from the spread its roughness gives, round the way a mirror
// facing n would send it; the antialiasing averages them to a soft,
// smeared reflection.
float3 mirroredWet(float3 p, float3 dir, float3 n, float rough, float dist, float2 px) {
  const float jit = mirrorDither(px), jit2 = mirrorDither(px.yx + 31.0);
  // (The half vector by GGX, its far tail cut short: rare bright strays
  // would sparkle.)
  const float a = rough * rough, e = 0.8 * jit2;
  const float c = sqrt((1.0 - e) / (1.0 + (a * a - 1.0) * e)), s = sqrt(max(1.0 - c * c, 0.0));
  const float3 t = normalize(cross(n, abs(n.x) < 0.9 ? float3(1, 0, 0) : float3(0, 0, 1))), b = cross(n, t);
  const float3 h = n * c + (t * cos(6.2831853 * jit) + b * sin(6.2831853 * jit)) * s;
  float3 r = reflect(dir, h);
  r = normalize(r + n * max(0.03 - dot(r, n), 0.0));
  const float4 hit = mirrorScene(p + n * 0.03, r, dist, jit, 12);
  // (A steep wet face can mirror the land below: the ground's own light.)
  float3 back = groundColor * 0.5;
  [branch] if (hit.a < 0.995 && r.y > 0.0) back = mirrorCanopy(p, r, mirrorSky(normalize(float3(r.x, max(r.y, 0.02), r.z))), jit);
  float3 col = lerp(back, hit.rgb, hit.a);
  return col / (1.0 + 0.25 * max(col.r, max(col.g, col.b)));  // (and no glint a firefly)
}

// The volumetric clouds' shape and light (R10b), written in the subset of
// HLSL that also compiles as GLSL with a few #defines (tools/clouds/
// preview.js renders it in a browser to tune the look off the Xbox): no
// implicit int-to-float, no scalar-to-vector assignments, no pow on
// vectors, no matrices. Used by cloud_noise_cs (bakes the noise once),
// clouds_cs (the march) and, for the shadows on the land, world_ps.
//
// The method is the one most games' skies now use (Schneider, "The
// real-time volumetric cloudscapes of Horizon Zero Dawn", SIGGRAPH 2015;
// Hillaire, "Physically based sky, atmosphere and cloud rendering in
// Frostbite", 2016): a 2D weather map says where there is cloud and how
// tall it stands; a 3D Perlin-Worley texture gives the big billows, a
// smaller Worley texture wears their edges into cauliflower; the sun's
// light through each point is marched towards it (Beer's law), with
// "octaves" of weaker, wider-reaching scattering standing in for the light
// bounced on through the cloud many times, which is what makes cumulus
// look white and soft rather than smoky.
//
// Callers define, before including:
//   float4 cloudShapeTex(float3 uvw)   the 128^3 shape texture, wrapping
//   float4 cloudDetailTex(float3 uvw)  the 32^3 detail texture, wrapping
//   float4 cloudMapTex(float2 uv)      the weather map, wrapping
// (none needed for the bakers, cloudShapeVoxel etc.)
#ifndef CLOUD_SHAPE_HLSLI
#define CLOUD_SHAPE_HLSLI

// ---------------------------------------------------------------------
// Tiling noise, for baking (cloud_noise_cs): every lattice wraps at
// `period` cells, so the textures tile.
float3 cnWrap(float3 cl, float period) { return cl - period * floor(cl / period); }
float3 cnHash3(float3 p) {
  // (Dave Hoskins' hash without sine: the same on every GPU.)
  p = frac(p * float3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return frac((p.xxy + p.yxx) * p.zyx);
}
float cnFade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
// Gradient (Perlin) noise, -1..1 roughly.
float cnGrad(float3 cell, float3 fr, float period) {
  float3 g = cnHash3(cnWrap(cell, period) + float3(17.0, 59.0, 3.0)) * 2.0 - float3(1.0, 1.0, 1.0);
  return dot(normalize(g + float3(1e-4, 0.0, 0.0)), fr);
}
float cnPerlin(float3 p, float period) {
  float3 i = floor(p), fr = p - floor(p);
  float u = cnFade(fr.x), v = cnFade(fr.y), w = cnFade(fr.z);
  float n000 = cnGrad(i, fr, period);
  float n100 = cnGrad(i + float3(1.0, 0.0, 0.0), fr - float3(1.0, 0.0, 0.0), period);
  float n010 = cnGrad(i + float3(0.0, 1.0, 0.0), fr - float3(0.0, 1.0, 0.0), period);
  float n110 = cnGrad(i + float3(1.0, 1.0, 0.0), fr - float3(1.0, 1.0, 0.0), period);
  float n001 = cnGrad(i + float3(0.0, 0.0, 1.0), fr - float3(0.0, 0.0, 1.0), period);
  float n101 = cnGrad(i + float3(1.0, 0.0, 1.0), fr - float3(1.0, 0.0, 1.0), period);
  float n011 = cnGrad(i + float3(0.0, 1.0, 1.0), fr - float3(0.0, 1.0, 1.0), period);
  float n111 = cnGrad(i + float3(1.0, 1.0, 1.0), fr - float3(1.0, 1.0, 1.0), period);
  return lerp(lerp(lerp(n000, n100, u), lerp(n010, n110, u), v), lerp(lerp(n001, n101, u), lerp(n011, n111, u), v), w);
}
// Perlin fbm, 0..1.
float cnPerlinFbm(float3 p, float period, int octaves) {
  float s = 0.0, amp = 1.0, norm = 0.0;
  for (int k = 0; k < octaves; k++) {
    s += amp * cnPerlin(p, period);
    norm += amp;
    p *= 2.0;
    period *= 2.0;
    amp *= 0.5;
  }
  return saturate(s / norm * 0.85 + 0.5);
}
// Worley (cellular) noise, inverted: 1 at a cell's point, falling to 0
// between them: the round billows.
float cnWorley(float3 p, float period) {
  float3 i = floor(p), fr = p - floor(p);
  float dm = 1.0;
  for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        float3 o = float3(float(x), float(y), float(z));
        float3 q = o + cnHash3(cnWrap(i + o, period)) - fr;
        dm = min(dm, dot(q, q));
      }
  return 1.0 - saturate(sqrt(dm));
}
float cnWorleyFbm(float3 p, float period) {
  return cnWorley(p, period) * 0.625 + cnWorley(p * 2.0, period * 2.0) * 0.25 + cnWorley(p * 4.0, period * 4.0) * 0.125;
}
float cnRemap(float v, float lo, float hi, float to0, float to1) {
  return to0 + (v - lo) / (hi - lo) * (to1 - to0);
}

// The shape texture's texel at uvw (0..1, tiling): r Perlin-Worley (soft
// Perlin billowed by Worley), g b a Worley at 4, 8, 16 cells a tile.
float4 cloudShapeVoxel(float3 uvw) {
  // (Each channel stretched to fill 0..1: the raw fbm sit in the middle.)
  float perlin = saturate((cnPerlinFbm(uvw * 4.0, 4.0, 5) - 0.25) / 0.5);
  float w0 = saturate((cnWorleyFbm(uvw * 4.0, 4.0) - 0.2) / 0.6);
  float w1 = saturate((cnWorleyFbm(uvw * 8.0, 8.0) - 0.2) / 0.6);
  float w2 = saturate((cnWorleyFbm(uvw * 16.0, 16.0) - 0.2) / 0.6);
  float pw = saturate(cnRemap(perlin, w0 - 1.0, 1.0, 0.0, 1.0));
  return float4(pw, w0, w1, w2);
}
// The detail texture's: Worley at 2, 4, 8 cells a tile.
float4 cloudDetailVoxel(float3 uvw) {
  float3 w = float3(cnWorleyFbm(uvw * 2.0, 2.0), cnWorleyFbm(uvw * 4.0, 4.0), cnWorleyFbm(uvw * 8.0, 8.0));
  return float4(saturate((w - float3(0.2, 0.2, 0.2)) / 0.6), 1.0);
}
// The weather map's texel at uv (0..1, tiling over kCloudMapSpan):
// r how much cloud wants to be there (patchy fields of cumulus with clear
// sky between: Perlin carved by large Worley cells), g how tall it may
// stand, b a slower pattern the showers' darkest cells follow.
float4 cloudMapTexel(float2 uv) {
  float3 p = float3(uv.x, uv.y, 0.37);
  float perlin = saturate((cnPerlinFbm(p * 5.0, 5.0, 5) - 0.3) / 0.4);
  float cells = saturate((cnWorleyFbm(p * 9.0, 9.0) - 0.25) / 0.5);
  float r = saturate(cells * (0.3 + 0.9 * perlin));
  float g = saturate((cnPerlinFbm(p * 3.0 + float3(0.0, 0.0, 0.5), 3.0, 3) - 0.3) / 0.4);
  float bl = saturate((cnPerlinFbm(p * 2.0 + float3(0.0, 0.0, 0.25), 2.0, 3) - 0.3) / 0.4);
  // a: a fair day's cumulus, smaller cells (~1.5 km) in loose fields with
  // clear sky round each (reference photos 2026-12-22: humilis and
  // mediocris over British fields and moor, not 4 km masses).
  float small = saturate((cnWorleyFbm(p * 18.0 + float3(0.0, 0.0, 0.61), 18.0) - 0.3) / 0.45);
  float fields = saturate((cnPerlinFbm(p * 7.0 + float3(0.0, 0.0, 0.83), 7.0, 4) - 0.25) / 0.5);
  float fair = saturate(small * (0.35 + 0.85 * fields));
  return float4(r, g, bl, fair);
}

// ---------------------------------------------------------------------
// The clouds. Positions in metres: x, z the world's, y above the camera.
static const float kCloudMapSpan = 36000.0;   // the weather map tiles every 36 km
static const float kCloudShapeSpan = 4500.0;  // the shape texture every 4.5 km (billows of 1.1 km to 280 m)
static const float kCloudDetailSpan = 600.0;  // the detail every 600 m (300 to 75 m)

// A weather's clouds (core/weather.h CloudLook), as the shaders get them.
//   look0: x cover (0..1), y the base (m above the camera), z the slab's top, w extinction per metre
//   look1: x the shade's darkening at the base (0..1), y rain falling from it (0..1),
//          z the wind's drift (m: x), w (z)
float cloudHeightFrac(float y, float4 look0) { return saturate((y - look0.y) / (look0.z - look0.y)); }

// How much cloud the weather map puts over x, z (0..1) and how tall it
// stands there (a fraction of the slab).
float2 cloudCoverAt(float2 xz, float4 look0, float4 look1) {
  float4 m = cloudMapTex((xz + look1.zw) / kCloudMapSpan);
  float cover = look0.x;
  // (Fair skies from the small cells, closing skies from the big ones.)
  m.r = lerp(m.a, m.r, saturate((cover - 0.62) / 0.2));
  // Fair days: scattered cells; as the cover rises they merge into a deck.
  float cv = saturate(cnRemap(m.r, 1.0 - cover, 1.0, 0.0, 1.0));
  cv = smoothstep(0.0, 1.0, saturate(cv * 1.6 + saturate(cover - 0.8) * 2.5 * m.r));
  // Past 0.84 the cells close into a deck: lumpy, but no gaps (overcast).
  cv = max(cv, (0.82 - 0.5 * look1.y) * saturate((cover - 0.84) / 0.05));  // (showers keep a few gaps)
  // Bigger cells stand taller, some much taller (congestus) where g says.
  float tall = saturate(0.25 + cv * 0.55 + m.g * 0.55);
  // (A fair day's cumulus have their tops at nearly the same level and are
  // wider than they are tall (WMO International Cloud Atlas, Cumulus
  // humilis and mediocris): most of the slab, whatever the cell's size.)
  float fairK = 1.0 - saturate((cover - 0.62) / 0.2);
  tall = lerp(tall, 0.75 + 0.25 * cv, fairK);
  return float2(cv, tall);
}

// The density at p (0..1 times look0.w per metre). detail: wear the edges
// with the small noise (left out for the light's march).
float cloudDensityAt(float3 p, float4 look0, float4 look1, float2 cov, float detail) {
  float h = cloudHeightFrac(p.y, look0);
  float rel = h / max(cov.y, 0.05);
  if (cov.x <= 0.0 || h <= 0.0 || rel >= 1.0) return 0.0;
  // The billows (the wind carries them, a little faster up high), and
  // the cell's own outline: together they must pass a bar that rises up
  // the cloud, so it stands on a flat base and rounds off into a dome.
  // (Fair cumulus round off sooner: domes, not boxes.)
  float fairK = 1.0 - saturate((look0.x - 0.62) / 0.2);
  float need = 0.5 + lerp(0.45 * rel * rel, 0.5 * rel, fairK);
  // A closed deck's underside: soft rolls of thicker and thinner cloud,
  // lighter and darker greys. (Carving it with the billows instead drew
  // their outlines as thin bright swirls, Xbox 0.1.454.84/.92.)
  float deckLow = saturate((look0.x - 0.84) / 0.05) * (1.0 - smoothstep(0.0, 0.3, rel));
  if (cov.x * 0.45 + 0.55 < need) return 0.0;
  // (A fair day's cells are only 1-2 km across: billows a third the size,
  // so each cloud is heaped from several, not one smooth lump: Xbox
  // 9398f9d read as smooth marshmallows.)
  float fairB = 1.0 - saturate((look0.x - 0.62) / 0.2);
  float3 q = (p + float3(look1.z, 0.0, look1.w) * (1.0 + 0.3 * h)) / kCloudShapeSpan * (1.0 + 2.0 * fairB);
  float4 s = cloudShapeTex(q * float3(1.0, 1.5, 1.0));
  float fbm = s.g * 0.625 + s.b * 0.25 + s.a * 0.125;
  float base = saturate((saturate(cnRemap(s.r, -(1.0 - fbm), 1.0, 0.0, 1.0)) - 0.6) / 0.35);
  float dens = saturate((base * 0.55 + cov.x * 0.45 - need) * 6.0) * smoothstep(0.0, 0.04, h);
  dens *= lerp(1.0, 0.15 + 0.85 * smoothstep(0.2, 0.8, base), deckLow);
  if (detail > 0.0 && dens > 0.0) {
    float3 dq = (p + float3(look1.z, 0.0, look1.w) * 1.4) / kCloudDetailSpan;
    float4 n = cloudDetailTex(dq);
    float hf = n.r * 0.625 + n.g * 0.25 + n.b * 0.125;
    // Wispy, torn at the base; billowing, cauliflower up the sides and top.
    // (Under rain cloud the base is heavy, not torn.)
    float erode = lerp(lerp(1.0 - hf, hf, look1.y), hf, saturate(h * 6.0));
    // (A fair day's small cumulus: billowed more deeply, so the tops read
    // as cauliflower, not smooth.)
    float billowK = 0.4 + 0.25 * (1.0 - saturate((look0.x - 0.62) / 0.2));
    dens = saturate(cnRemap(dens, erode * billowK * detail, 1.0, 0.0, 1.0));
  }
  return dens;
}

float cloudHg(float cs, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(1.0 + g2 - 2.0 * g * cs, 1e-4), 1.5));
}
// Forward scattering (the silver lining round a cloud in front of the
// sun) with some back; `soft` widens it for the multiple-scattering octaves.
float cloudPhase(float cosA, float soft) {
  return lerp(cloudHg(cosA, 0.75 * soft), cloudHg(cosA, -0.2 * soft), 0.35) * 4.0 * 3.14159265;
}

// ---------------------------------------------------------------------
// Weather that arrives (core/weather.h Front): a shower as a place in the
// sky, a band of rain cloud with an edge, that comes up over the horizon,
// passes over the rider and goes off again. The sky's own look (look0,
// look1) holds outside the band and the storm's inside it, one going over
// into the other across the ragged edge.
struct CloudSky {
  float4 look0, look1;  // outside the band
  float4 storm;         // inside it: cover, base, top, extinction
  float4 front;         // x, y: the way it travels (unit, world x z); z: how far along that its leading
                        // edge is (m, dot(world xz, xy)); w: how deep the band is (m), 0 none
  float2 at;            // the camera's x, z
  float stormRain;      // the rain under it, 0..1
};
static const float kFrontEdge = 1200.0;  // half the width its edges go over in (core/weather.cpp)

// How far into the band x, z is: 0 outside .. 1 inside. Its edges bulge
// and trail by up to a kilometre, away from the rider: over them it is as
// core/weather.cpp has it, so the rain starts as the cloud comes over.
float cloudStormAt(float2 xz, CloudSky k) {
  float back = k.front.z - dot(xz, k.front.xy);  // metres behind the leading edge
  if (back < -2400.0 || back > k.front.w + 2400.0) return 0.0;
  float rag = cloudMapTex((xz + k.look1.zw) * 3.0 / kCloudMapSpan).g - 0.5;
  back += rag * 2400.0 * saturate(length(xz - k.at) / 5000.0);
  return smoothstep(-kFrontEdge, kFrontEdge, back) * (1.0 - smoothstep(k.front.w - kFrontEdge, k.front.w + kFrontEdge, back));
}
// The looks at x, z (l0, l1 as look0, look1).
void cloudLooksAt(float2 xz, CloudSky k, out float4 l0, out float4 l1) {
  l0 = k.look0;
  l1 = k.look1;
  if (k.front.w > 0.0) {
    float s = cloudStormAt(xz, k);
    // (The cloud closes over well inside its edge: under the thick of the
    // rain there is no blue to be seen, build server c5824df.)
    l0 = lerp(k.look0, k.storm, saturate(s * 1.6));
    l1.x = lerp(k.look1.x, 0.3 - 0.24 * k.stormRain, s);  // (core/weather.cpp cloudLook's baseShade)
    l1.y = k.stormRain * s;
  }
}

// The rainbow: the light a sheet of sunlit drops sends back along dir, by
// the angle from the point opposite the sun. The primary bow has its red
// outside at 42 degrees and its violet inside at 40; the secondary, fainter,
// is the other way round, red at 50 and violet at 53; inside the primary
// the sky is brighter, between the two it is darkest (WMO International
// Cloud Atlas, Primary rainbow; UNSW Physics, Alexander's dark band). Each
// colour is spread by the sun's own half degree and more by small drops.
float3 rainbowAt(float3 dir, float3 sun) {
  float deg = degrees(acos(clamp(-dot(dir, sun), -1.0, 1.0)));
  if (deg > 58.0) return float3(0.0, 0.0, 0.0);
  float3 q1 = (float3(deg, deg, deg) - float3(42.0, 41.4, 40.8)) / float3(0.60, 0.55, 0.60);
  float3 q2 = (float3(deg, deg, deg) - float3(50.6, 51.7, 52.9)) / float3(1.0, 0.9, 1.0);
  float3 bow = exp(-q1 * q1) + 0.13 * exp(-q2 * q2);
  float inside = (1.0 - smoothstep(39.5, 42.0, deg)) * lerp(0.06, 0.2, saturate(deg / 40.0));
  return bow + float3(1.0, 1.0, 1.0) * inside;
}

// The rain hanging under the band, out to tMax metres along a ray: grey
// against the light, paler where the sun gets in under the cloud, with the
// bow in it. The light it adds, and how much of what's behind shows. The
// sky (clouds_cs) and the land (world_ps throughAir) both use it, so a
// shaft runs unbroken from the cloud down in front of the hills.
//   skyCol: the sky's light into the land's shade; sunCol: the sun's on the land.
float4 cloudShafts(float3 cam, float3 dir, float tMax, float3 sun, float3 sunCol, float3 skyCol, CloudSky k, float jit) {
  float4 none = float4(0.0, 0.0, 0.0, 1.0);
  if (k.front.w <= 0.0) return none;
  float q0 = k.front.z - dot(cam.xz, k.front.xy), qd = -dot(dir.xz, k.front.xy);
  // (The stretch of the ray inside the band, its edges' width allowed.)
  float lo = -kFrontEdge, hi = k.front.w + kFrontEdge;
  float slope = abs(qd) > 1e-3 ? qd : 1e-3;
  float ta = (lo - q0) / slope, tb = (hi - q0) / slope;
  float t0 = max(min(ta, tb), 0.0), t1 = min(max(ta, tb), min(tMax, 25000.0));
  if (dir.y > 0.0) t1 = min(t1, (k.storm.y + 150.0) / max(dir.y, 1e-3));
  if (t1 <= t0) return none;
  float dt = (t1 - t0) / 6.0;
  float into = dot(sun.xz, k.front.xy);  // > 0: the sun stands over the leading side
  float od = 0.0, odSun = 0.0;
  for (int j = 0; j < 6; j++) {
    float3 p = cam + dir * (t0 + (float(j) + jit) * dt);
    float s = cloudStormAt(p.xz, k);
    // In shafts a kilometre or so across, heavier under the big cells.
    float cell = cloudMapTex((p.xz + k.look1.zw) * 2.0 / kCloudMapSpan).r;
    float rain = s * s * (0.2 + 1.5 * smoothstep(0.25, 0.75, cell)) * dt;
    od += rain;
    // How far the sunlight has come through the band to reach it.
    float back = k.front.z - dot(p.xz, k.front.xy);
    float through = (into > 0.0 ? max(back, 0.0) : max(k.front.w - back, 0.0)) / max(abs(into), 0.1);
    odSun += rain * exp(-through / 1500.0);
  }
  float sigma = 0.0020 * k.stormRain;
  float tr = exp(-od * sigma);
  float lit = odSun / max(od, 1.0);
  float3 col = (skyCol * 0.32 + sunCol * 0.08 * lit) * (1.0 - tr);
  col += sunCol * rainbowAt(dir, sun) * (0.13 * (1.0 - exp(-odSun * sigma * 1.5)));
  return float4(col, tr);
}

// The sunlight reaching p, through the cloud between it and the sun: six
// growing steps towards the sun. Returns the optical depth.
float cloudSunDepth(float3 p, float3 sun, CloudSky sky) {
  float od = 0.0, ls = 60.0;
  float3 q = p;
  for (int j = 0; j < 6; j++) {
    q += sun * ls;
    float4 look0, look1;
    cloudLooksAt(q.xz, sky, look0, look1);
    float2 cov = cloudCoverAt(q.xz, look0, look1);
    od += cloudDensityAt(q, look0, look1, cov, j < 2 ? 1.0 : 0.0) * ls * look0.w;
    ls *= 1.9;
  }
  return od;
}

// The cloud along a view ray from the camera (dir unit, upwards): light
// (premultiplied) and how much of the sky behind shows. jit 0..1: where
// in its first step the march starts (a different value each pixel and
// frame; the reprojection averages them).
//   sun: towards the sun; sunCol: its light above the cloud;
//   ambTop / ambBase: the sky's light on the tops and into the bases.
// How much of the shower's darkness reaches cloud this far off
// (horizontal metres): all of it overhead, none past about 18 km.
float cloudRainNear(float dist) { return 1.0 - smoothstep(7000.0, 18000.0, dist); }

float4 cloudMarch(float3 cam, float3 dir, float3 sun, float3 sunCol, float3 ambTop, float3 ambBase,
                  CloudSky sky, float jit, out float depth) {
  depth = 0.0;
  if (dir.y < 0.01) return float4(0.0, 0.0, 0.0, 1.0);
  float4 look0 = sky.look0, look1 = sky.look1;
  bool front = sky.front.w > 0.0;
  // (With a front about, the slab from the lower base to the higher top.)
  float t0 = (front ? min(look0.y, sky.storm.y) : look0.y) / dir.y, t1 = (front ? max(look0.z, sky.storm.z) : look0.z) / dir.y;
  if (t0 > 60000.0) return float4(0.0, 0.0, 0.0, 1.0);
  t1 = min(t1, t0 + 24000.0);
  // Steps: finer looking up (the near clouds, big on screen), coarser
  // towards the horizon, never under 55 m.
  int n = int(clamp((t1 - t0) / 55.0, 8.0, 64.0));
  float dt = (t1 - t0) / float(n);
  // Inside cloud, shorter steps. The cloud is so dense (a full step low
  // down is 375 m, at 0.05 per metre) that a pixel's light came from the
  // one step that landed in it: from a different depth into the cloud
  // each frame, so a different light, which the running average couldn't
  // hide (the shimmer, Xbox 2026-12-13/16). So the march strides empty
  // air, and on finding cloud steps back a stride and walks it in steps of
  // ds (a quarter stride, at least 40 m: an eighth cost 0.8-1 ms on the
  // Xbox for a little less flicker), back to striding after a run of
  // empty ones.
  float ds = min(dt, max(dt * 0.25, 40.0));
  float cosA = dot(dir, sun);
  // Into the bases: the sky's light, greyed (a cumulus' underside is grey,
  // not the sky's blue: reference photos 2026-12-22), and the sun's off
  // the land below (fields and moor give back a tenth or so of it).
  float3 lumW = float3(0.2126, 0.7152, 0.0722);
  float3 baseIn = lerp(ambBase, float3(1.0, 1.0, 1.0) * dot(ambBase, lumW), 0.55) + sunCol * (0.09 * saturate(sun.y) * (1.0 - look1.y));
  float3 col = float3(0.0, 0.0, 0.0);
  float trans = 1.0, depthW = 0.0;
  float t = t0 + jit * dt, stride = dt;
  int empty = 0;
  for (int k = 0; k < 128; k++) {
    if (t >= t1 || trans < 0.01) break;
    float3 p = cam + dir * t;
    if (front) cloudLooksAt(p.xz, sky, look0, look1);
    float2 cov = cloudCoverAt(p.xz, look0, look1);
    // (The fine detail fades out with distance, where it would only
    // shimmer: a texel of it is 22 m.)
    float dens = cov.x > 0.0 ? cloudDensityAt(p, look0, look1, cov, saturate(1.6 - t / 12000.0)) : 0.0;
    if (dens <= 0.0) {
      empty++;
      if (stride < dt && empty >= 4) stride = dt;  // (out of it: stride again)
      t += stride;
      continue;
    }
    if (stride > ds) {  // (into cloud: back up and walk in)
      stride = ds;
      t = max(t - dt, t0) + ds * jit;
      empty = 0;
      continue;
    }
    empty = 0;
    float h = cloudHeightFrac(p.y, look0);
    float od = cloudSunDepth(p, sun, sky);
    // Octaves of scattering: each weaker, reaching further through the
    // cloud, and less forward (Wrenninge 2013).
    float scat = 0.0, oa = 1.0, ob = 1.0, oc = 1.0;
    for (int o = 0; o < 3; o++) {
      scat += oa * exp(-od * ob) * cloudPhase(cosA, oc);
      oa *= 0.5;
      ob *= 0.5;
      oc *= 0.5;
    }
    // Thin edges facing away from the sun are darker ("powder").
    float powder = lerp(1.0, 1.0 - exp(-dens * look0.w * 140.0), 0.6 * saturate(0.5 - 0.5 * cosA));
    float3 sunLit = sunCol * min(scat, 3.0) * powder * 1.8;
    // The sky's light: full on the tops, less into the bases (the ground
    // under them is dark), still less deep inside.
    float3 amb = lerp(baseIn, ambTop, saturate(h * 1.4)) * lerp(0.6, 0.4, saturate(dens * 1.5));
    // Under a shower's towers the cloud piled above shuts out the sky's
    // light and the sun's alike: dark cores where it rains, paler where
    // the deck is thin (cov.y: how tall the cell, h: how far up we are).
    float above = cov.x * cov.y * (1.0 - h);
    // (A shower is a few cells wide: the cloud far off, beyond it, is out
    // of the rain and lit, the bright band under the storm's edge.)
    float wet = look1.y * cloudRainNear(t * length(dir.xz));
    float shade = lerp(1.0, 0.15 + 0.85 * exp(-above * 3.0), wet);
    // (A front's own side, seen across the land with the sun on it, stands
    // white over its dark base: the march has the cloud's shade already.)
    float3 light = (sunLit * (1.0 - (front ? 0.75 : 0.8) * wet) + amb) * shade;
    float sigma = max(dens * look0.w, 1e-6);
    float stepT = exp(-sigma * stride);
    // (Energy-conserving: the light scattered over the step, Hillaire 2016.)
    col += trans * light * (1.0 - stepT);
    depthW += trans * (1.0 - stepT) * t;
    trans *= stepT;
    t += stride;
  }
  float opacity = 1.0 - trans;
  depth = opacity > 1e-3 ? depthW / opacity : t0;
  return float4(col, trans);
}

// Rain falling from the cloud's base (look1.y): grey curtains hanging under
// the thickest cells, seen across the land, fading near the camera (the
// rain round the rider is the screen's own). Returns the curtains' light
// and how much they let through.
float4 cloudRainCurtains(float3 cam, float3 dir, float3 ambBase, float4 look0, float4 look1, float jit) {
  if (look1.y <= 0.0) return float4(0.0, 0.0, 0.0, 1.0);
  float tMax = dir.y > 0.0 ? min(look0.y / max(dir.y, 1e-3), 30000.0) : 30000.0;
  float tMin = 1500.0;
  if (tMax <= tMin) return float4(0.0, 0.0, 0.0, 1.0);
  float dt = (tMax - tMin) / 10.0;
  float od = 0.0;
  for (int k = 0; k < 10; k++) {
    float3 p = cam + dir * (tMin + (float(k) + jit) * dt);
    if (p.y < -400.0) break;
    float4 m = cloudMapTex((p.xz + look1.zw) / kCloudMapSpan);
    float2 cov = cloudCoverAt(p.xz, look0, look1);
    // Only from the big, tall cells, in streaks (the map's slow pattern).
    float cell = saturate((cov.x - 0.55) * 3.0) * saturate((cov.y - 0.6) * 3.0) * saturate(m.b * 2.2 - 0.5);
    od += cell * dt;
  }
  float tau = od * 0.00012 * look1.y;
  float tr = exp(-tau);
  return float4(ambBase * 0.85 * (1.0 - tr), tr);
}

// How much of the sun gets through the clouds to a point on the land
// (1: clear), cheaply: the weather map's cover straight up the sun's line,
// at a third of the way up the slab.
float cloudSunOnLand(float3 rel, float3 sun, CloudSky sky) {
  if (sun.y < 0.02) return 1.0;
  float4 look0 = sky.look0, look1 = sky.look1;
  float up = look0.y + 0.3 * (look0.z - look0.y) - rel.y;
  float2 xz = rel.xz + sun.xz / max(sun.y, 0.08) * up;
  if (sky.front.w > 0.0) cloudLooksAt(xz, sky, look0, look1);
  float2 cov = cloudCoverAt(xz, look0, look1);
  float thick = cov.x * cov.y;
  return lerp(1.0, 0.25, smoothstep(0.0, 0.25, thick));
}

// Sunbeams through gaps in the clouds: the air along a view ray, from
// `from` metres out to dist, a few kilometres or the cloud's base, is lit
// where the clouds let the sun through and dark where they don't. Only the
// difference from the air to either side, across the sun's way: beams and
// the darker lanes between them. (All of the light, or its difference from
// the whole sky's mean, was a glow round the sun that paled the view.)
// thick: the haze, per metre at the ground; sunCol with the scattering's
// phase in it; jit 0..1.
static const int kBeamSteps = 18;  // (10 left a faint pattern of dots in the strongest beams: Xbox 13c24c14)
static const float kBeamAside = 500.0;  // metres to either side
// As cloudSunOnLand, with the ragged edges a cloud has: the thin places and
// holes near its rim are what part the light into beams.
float beamSun(float3 p, float3 sun, CloudSky sky) {
  float4 look0 = sky.look0, look1 = sky.look1;
  float2 xz = p.xz + sun.xz / max(sun.y, 0.08) * (look0.y + 0.15 * (look0.z - look0.y) - p.y);
  if (sky.front.w > 0.0) cloudLooksAt(xz, sky, look0, look1);
  float2 cov = cloudCoverAt(xz, look0, look1);
  float rag = cloudMapTex((xz + look1.zw) / 5200.0).r - 0.5;
  return 1.0 - smoothstep(0.05, 0.3, cov.x * cov.y + rag * 0.7 * smoothstep(0.0, 0.1, cov.x));
}
float3 cloudBeams(float3 cam, float3 dir, float from, float dist, float3 sun, float3 sunCol, float3 ambient,
                  CloudSky sky, float thick, float jit) {
  float far = min(dist, 9000.0);
  // (The clouds' base is metres above the camera.)
  if (dir.y > 0.005) far = min(far, 0.95 * sky.look0.y / dir.y);
  if (far < from * 1.2) return float3(0.0, 0.0, 0.0);
  float2 aside = float2(-sun.z, sun.x) / max(length(sun.xz), 0.001) * kBeamAside;
  float ratio = pow(max(far / from, 1.0), 1.0 / float(kBeamSteps));
  float sum = 0.0, all = 0.0, trans = 1.0, t0 = from;
  for (int k = 0; k < kBeamSteps; k++) {
    float t1 = t0 * ratio;
    float3 rel = dir * lerp(t0, t1, jit);
    float3 p = float3(cam.x + rel.x, rel.y, cam.z + rel.z);
    float3 q = float3(aside.x, 0.0, aside.y);
    // (The haze thins with height, by e in 1400 m, as world_ps's.)
    float through = exp(-thick * exp(-max(rel.y, 0.0) / 1400.0) * (t1 - t0));
    float w = trans * (1.0 - through);
    sum += w * (beamSun(p, sun, sky) - 0.5 * (beamSun(p + q, sun, sky) + beamSun(p - q, sun, sky)));
    all += w;
    trans *= through;
    t0 = t1;
  }
  // (The lanes darken in grey, and by no more than the haze has to give:
  // taking the sun's or the sky's own colour off tinted the hills behind.)
  float light = sum * 0.65;  // (0.16 could only be seen with the difference magnified: build server a3a7f463)
  if (light >= 0.0) return sunCol * light;
  float grey = max(light * dot(sunCol, float3(0.2126, 0.7152, 0.0722)), -0.6 * all * dot(ambient, float3(0.2126, 0.7152, 0.0722)));
  return float3(grey, grey, grey);
}
#endif

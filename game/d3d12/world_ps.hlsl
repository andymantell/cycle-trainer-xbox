#include "world.hlsli"
#include "atmosphere.hlsli"
#include "clouds.hlsli"

Texture2DArray<float> shadowMap : register(t0);  // a slice per cascade
// The photo materials, a layer each (core/material.h, layer = id - 1):
// colour (sRGB, so sampled linear), normal (x, y), and surface (r
// roughness, g height, b ambient occlusion).
Texture2DArray albedoTex : register(t1);
Texture2DArray normalTex : register(t2);
Texture2DArray surfaceTex : register(t3);
Texture2D skyLut : register(t4);  // the sky-view table (atmosphere.hlsli)
SamplerState aniso : register(s0);
SamplerState pointClamp : register(s1);
SamplerComparisonState shadowCmp : register(s2);
// The canopy map, blurred (canopy_cs): rgb the mean colour of what's
// overhead times its cover, a the cover; and the mean height of its tops.
Texture2D canopyMap : register(t12);
Texture2D<float> canopyTop : register(t13);
SamplerState linearWrap : register(s3);
// The volumetric clouds' weather map (cloud_shape.hlsli): their shadows.
Texture2D cloudMap : register(t14);
float4 cloudShapeTex(float3 uvw) { return float4(0, 0, 0, 0); }  // (not marched here)
float4 cloudDetailTex(float3 uvw) { return float4(0, 0, 0, 0); }
float4 cloudMapTex(float2 uv) { return cloudMap.SampleLevel(linearWrap, uv, 0); }
#include "cloud_shape.hlsli"
#include "sky_ambient.hlsli"
CloudSky cloudSky() {
  CloudSky k;
  k.look0 = cloudLook0;
  k.look1 = cloudLook1;
  k.storm = cloudStorm;
  k.front = cloudFront;
  k.at = camPos.xz;
  k.stormRain = frontRain.x;
  return k;
}
// How much sun the clouds overhead let through to a point (1: clear).
float cloudShade(float3 world) {
  if (cloudLook0.x <= 0.0) return cloudSun(world, camPos, sunDir, time, cloudCut(weather.x));
  return cloudSunOnLand(float3(world.x, world.y - camPos.y, world.z), sunDir, cloudSky());
}

static const float PI = 3.14159265;

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  float4 matA : MATWEIGHTA;
  float3 matB : MATWEIGHTB;
  float3 prevClip : PREVCLIP;  // last frame's clip x, y, w
  float2 uv : TEXCOORD;
  nointerpolation float lodAt : LODAT;  // (lodCut: an instanced model's distance, detail_vs; 0 else)
};

struct Surface {
  float3 albedo;
  float3 n;
  float rough;
  float ao;
  float height;
};

float3 unpackNormal(float2 xy) {
  float2 v = xy * 2.0 - 1.0;
  return float3(v, sqrt(saturate(1.0 - dot(v, v))));
}

// How the world position changes across a pixel (ddx, ddy), taken once at
// the top of main: the texture reads below use them (SampleGrad), so they
// can sit in real branches and cost nothing where they're skipped.
struct Grads {
  float3 dx, dy;
};

// Cheap smooth noise in 0..1 from the world position (for the macro variation).
float hash21(float2 q) {
  float3 p3 = frac(float3(q.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return frac((p3.x + p3.y) * p3.z);
}
float noise2(float2 q) {
  float2 i = floor(q), f2 = frac(q);
  float2 u = f2 * f2 * (3.0 - 2.0 * f2);
  return lerp(lerp(hash21(i), hash21(i + float2(1, 0)), u.x), lerp(hash21(i + float2(0, 1)), hash21(i + float2(1, 1)), u.x), u.y);
}
// The same in three dimensions (the rider's mud, in his parts' own space).
float hash31(float3 q) {
  float3 p3 = frac(q * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return frac((p3.x + p3.y) * p3.z);
}
float noise3(float3 q) {
  float3 c = floor(q), f3 = frac(q);
  float3 u = f3 * f3 * (3.0 - 2.0 * f3);
  float2 e = float2(1, 0);
  float lo = lerp(lerp(hash31(c), hash31(c + e.xyy), u.x), lerp(hash31(c + e.yxy), hash31(c + e.xxy), u.x), u.y);
  float hi = lerp(lerp(hash31(c + e.yyx), hash31(c + e.xyx), u.x), lerp(hash31(c + e.yxx), hash31(c + e.xxx), u.x), u.y);
  return lerp(lo, hi, u.z);
}
#include "farcover.hlsli"

// GPU probe and --ground-reads every: the ground's photos all read, also
// where they add nothing (as before 2026-12-23).
bool everyRead() { return meanOff < -0.5; }

// One read of a layer's three photos with no visible repeat (after Inigo
// Quilez, "texture repetition", technique 3): a smooth noise over the
// tiles picks one of 8 offsets of the photo, and where it moves from one
// to the next the two reads blend (by their brightness, so the change
// reads as patches, not a cross-fade). Shifts only, no turns, so the
// normal map needs no change. Twice the reads of a plain sample, but only
// where the two blend: f - 0.1 d is under 0.2 or over 0.8, whatever the two
// photos hold, wherever f is within 0.1 of a whole offset.
void sampleNoTile(uint layer, float2 uv, float2 gx, float2 gy, out float3 a, out float3 sf, out float2 nxy) {
  float k = noise2(uv * 0.45) * 8.0;
  float i = floor(k), f = frac(k);
  float2 oa = frac(sin(float2(3.0, 7.0) * i) * 43.17), ob = frac(sin(float2(3.0, 7.0) * (i + 1.0)) * 43.17);
  const bool every = everyRead();
  float3 a0 = 0, a1 = 0;
  [branch] if (f < 0.9 || every) a0 = albedoTex.SampleGrad(aniso, float3(uv + oa, layer), gx, gy).rgb;
  [branch] if (f > 0.1 || every) a1 = albedoTex.SampleGrad(aniso, float3(uv + ob, layer), gx, gy).rgb;
  float d = dot(a0 - a1, float3(0.33, 0.33, 0.33));
  float b = smoothstep(0.2, 0.8, f - 0.1 * d);
  a = lerp(a0, a1, b);
  [branch] if (b < 0.999) {
    sf = surfaceTex.SampleGrad(aniso, float3(uv + oa, layer), gx, gy).rgb;
    nxy = normalTex.SampleGrad(aniso, float3(uv + oa, layer), gx, gy).rg;
  } else {
    sf = 0, nxy = 0.5;
  }
  [branch] if (b > 0.001) {
    float3 sf1 = surfaceTex.SampleGrad(aniso, float3(uv + ob, layer), gx, gy).rgb;
    float2 n1 = normalTex.SampleGrad(aniso, float3(uv + ob, layer), gx, gy).rg;
    sf = b < 0.999 ? lerp(sf, sf1, b) : sf1;
    nxy = b < 0.999 ? lerp(nxy, n1, b) : n1;
  }
}

// One material layer at one tiling, laid on from three sides (triplanar),
// so neither the land nor the rocks need texture coordinates. Normals:
// "whiteout" blending onto the surface's own. Albedo and surface are the
// photo's own here; material() below keys them to the vertex colour.
void triplanar(uint layer, float3 p, Grads g, float3 n, float scale, out float3 a, out float3 sf, out float3 nw) {
  // Which sides it's laid on from: by the triangle's own facing, not the
  // smoothed normal, which on big steep triangles of land (far off) can
  // still point well up and would lay the top projection down a cliff,
  // smearing it into long streaks.
  float3 face = cross(g.dx, g.dy);
  // (Only where the two disagree that much, so ordinary facets, with
  // their soft normals, don't each switch projection at their edges.)
  float3 fn = dot(face, face) > 1e-12 ? abs(normalize(face)) : abs(n);
  float3 pick = lerp(abs(n), fn, saturate((abs(n.y) - fn.y - 0.15) * 4.0));
  float3 w = pow(pick, 4.0);
  w /= w.x + w.y + w.z;
  // A side with under a sixteenth of the say is left out, the others taking
  // its share as it fades to nothing: a gentle slope is one projection.
  [flatten] if (!everyRead()) {
    w = max(w - 0.06, 0.0);
    w /= w.x + w.y + w.z;
  }
  a = 0, sf = 0, nw = 0;
  // Side projections run v down the world's y, so a photo's up is up.
  [branch] if (w.x > 0.02) {
    float2 uv = float2(p.z, -p.y) * scale;
    float2 gx = float2(g.dx.z, -g.dx.y) * scale, gy = float2(g.dy.z, -g.dy.y) * scale;
    float3 pa, ps;
    float2 pn;
    sampleNoTile(layer, uv, gx, gy, pa, ps, pn);
    a += w.x * pa;
    sf += w.x * ps;
    float3 t = unpackNormal(pn);
    t.y = -t.y;  // the texture's +v is the world's -y here
    t = float3(t.xy + n.zy, abs(t.z) * n.x);
    nw += w.x * t.zyx;
  }
  [branch] if (w.y > 0.02) {
    float2 uv = p.xz * scale;
    float2 gx = g.dx.xz * scale, gy = g.dy.xz * scale;
    float3 pa, ps;
    float2 pn;
    sampleNoTile(layer, uv, gx, gy, pa, ps, pn);
    a += w.y * pa;
    sf += w.y * ps;
    float3 t = unpackNormal(pn);
    t = float3(t.xy + n.xz, abs(t.z) * n.y);
    nw += w.y * t.xzy;
  }
  [branch] if (w.z > 0.02) {
    float2 uv = float2(p.x, -p.y) * scale;
    float2 gx = float2(g.dx.x, -g.dx.y) * scale, gy = float2(g.dy.x, -g.dy.y) * scale;
    float3 pa, ps;
    float2 pn;
    sampleNoTile(layer, uv, gx, gy, pa, ps, pn);
    a += w.z * pa;
    sf += w.z * ps;
    float3 t = unpackNormal(pn);
    t.y = -t.y;
    t = float3(t.xy + n.xy, abs(t.z) * n.z);
    nw += w.z * t.xyz;
  }
}

// One layer's photo, as it is (before the vertex colour keys it), at the
// tiling `scale`. Against visible repeats: up close the photo at its own
// size; from a little way off a second read at 3.7 times the size takes
// over (the near one's pattern would show from above).
void photo(uint layer, float3 p, Grads g, float3 n, float scale, float dist, out float3 a, out float3 sf, out float3 nw) {
  float wide = smoothstep(20.0, 60.0, dist);
  a = 0, sf = 0, nw = 0;
  [branch] if (wide < 0.99) {
    triplanar(layer, p, g, n, scale, a, sf, nw);
  }
  [branch] if (wide > 0.01) {
    float3 a2, sf2, nw2;
    triplanar(layer, p, g, n, scale * 0.27, a2, sf2, nw2);
    a = lerp(a, a2, wide);
    sf = lerp(sf, sf2, wide);
    nw = lerp(nw, nw2, wide);
  }
}

// A layer's average colour and surface: its smallest mip.
void layerMean(uint layer, out float3 mean, out float3 meanSf) {
  mean = 0.5, meanSf = 0.5;
  [branch] if (meanOff < 0.5) {
    mean = albedoTex.SampleLevel(aniso, float3(0.5, 0.5, layer), 16).rgb;
    meanSf = surfaceTex.SampleLevel(aniso, float3(0.5, 0.5, layer), 16).rgb;
  }
}

// One Material slot (core/material.h: 0 Rock .. 6 Snow), with the photos
// the biome gives it (slotA, slotB). The vertex colour sets the hue, as far
// as the slot's key says: the photo is scaled so its average comes out as
// that colour, and its detail stays (key 1); at 0 the photo's own colours
// show. Patches of a second photo lie through it in drifts with ragged
// edges, where the higher of the two surfaces shows first. Far off, each
// fades to its average.
Surface material(uint slot, float3 p, Grads g, float3 n, float3 tint, float dist, float patchMul, float4 floorIn) {
  Surface s;
  const float4 A = slotA[slot], B = slotB[slot];
  uint layer = uint(A.x);
  float scale = matScale[slot / 4][slot % 4];
  float key = B.x;
  // Where the patches are, 0..1.
  float v = 0.0;
  [branch] if (A.y >= 0.0 && patchMul > 0.01) {
    float2 q = p.xz * A.w + float2(slot * 13.7, slot * 5.3);
    float f = noise2(q) * 0.6 + noise2(q * 2.7 + 9.1) * 0.28 + noise2(q * 9.0 + 3.3) * 0.12;
    float t = lerp(0.72, 0.28, A.z * patchMul) + 0.4 * (1.0 - patchMul);
    v = smoothstep(t - 0.07, t + 0.07, f);
  }
  // The woodland floor under the canopy (floorCover; floorIn x how much
  // 0..1, y 1 where this pixel takes its second layer, z its shade 0..1,
  // damp and dark to dry and pale): it takes the patches' place, the
  // land's photo meeting its litter by height, more softly than patches
  // (hard-edged islands on the Xbox). Its two layers mix by a dither the
  // antialiasing blends, so neither ends at a line. (In place of more
  // photo() calls: fxc 5.0 overflows its stack on this shader with any
  // more of them inlined.)
  uint vl = uint(max(A.y, 0.0));
  float vScale = B.z, vKey = B.y, edgeSoft = 0.3;
  // (The litter's shade: wetter and darker in drifts, drier and paler in
  // others, so it isn't one even carpet. Andy 2026-12-18: "too uniform".)
  const float3 litterTone = lerp(float3(0.66, 0.62, 0.56), float3(1.16, 1.15, 1.1), floorIn.z);
  float3 vTone = 1.0;
  // (w 1: this pixel shows the floor in the patches' place, else the
  // land's own patches: chosen by a dither with the floor's cover, so
  // where the land has patches of its own, twigs and litter in Spring's
  // woods, the one doesn't end at a line where the other starts.)
  const float fk = slot == 4 ? 0.0 : saturate(floorIn.x);
  [branch] if (fk > 0.02 && floorIn.w > 0.5) {
    const bool second = floorIn.y > 0.5 && floorLook.y >= 0.0;
    vl = uint(second ? floorLook.y : floorLook.x), vScale = second ? floorTile.y : floorTile.x, vKey = floorTile.z;
    v = fk, vTone = litterTone, edgeSoft = 0.65;
  }
  float3 a = 0, sf = 0, nw = 0, mean, meanSf;
  layerMean(layer, mean, meanSf);
  [branch] if (v < 0.99) {
    photo(layer, p, g, n, scale, dist, a, sf, nw);
  }
  // Tarmac (slot 5, Material::Asphalt): the photo's cracks came round
  // every few metres, the same few lines over and over (Andy: "a repeating
  // striped crack"). A real road cracks in stretches, where it's old or
  // the ground under it moves, and is whole between: so the cracks (the
  // photo darker than its average, and its bumps) show only in patches a
  // few tens of metres across, and fill in elsewhere.
  [branch] if (slot == 5) {
    float worn = smoothstep(0.45, 0.8, noise2(p.xz * 0.045) * 0.75 + noise2(p.xz * 0.17 + 31.0) * 0.25);
    float3 whole = max(a, mean * 0.92);
    a = lerp(whole, a, worn);
    nw = lerp(n * max(length(nw), 1e-3), nw, 0.35 + 0.65 * worn);
  }
  float3 ratio = lerp(1.0, clamp(tint / max(mean, 0.01), 0.0, 4.0), key);
  float3 farCol = mean * ratio;
  a *= ratio;
  [branch] if (v > 0.01) {
    float3 va, vsf, vnw, vmean, vmeanSf;
    layerMean(vl, vmean, vmeanSf);
    photo(vl, p, g, n, vScale, dist, va, vsf, vnw);
    // The woodland floor's litter in relief (Andy 2026-12-18: a patch of
    // leaves "looks really flat - it would have some relief in reality"):
    // its bumps steeper and the gaps between the leaves darker, as a loose
    // layer a few centimetres deep is.
    [branch] if (edgeSoft > 0.5) {
      vnw = normalize(n + (vnw - n * dot(vnw, n)) * 2.4);
      vsf.b *= lerp(0.45, 1.0, saturate(vsf.g * 1.4));
    }
    float3 vratio = lerp(1.0, clamp(tint / max(vmean, 0.01), 0.0, 4.0), vKey) * vTone;
    va *= vratio;
    // The edge: by the two surfaces' heights (the photos' g), so it runs
    // round the stones and clumps rather than along the noise's smooth line.
    float k = 1.0;
    [branch] if (v < 0.99) {
      float top = max(sf.g + 1.0 - v, vsf.g + v) - edgeSoft;
      float b0 = max(sf.g + 1.0 - v - top, 0.0), b1 = max(vsf.g + v - top, 0.0);
      k = b1 / max(b0 + b1, 1e-4);
    }
    a = lerp(a, va, k);
    sf = lerp(sf, vsf, k);
    nw = lerp(nw, vnw, k);
    farCol = lerp(farCol, vmean * vratio, v);
    meanSf = lerp(meanSf, vmeanSf, v);
  }
  float far = smoothstep(150.0, 700.0, dist);
  s.albedo = lerp(a, farCol, far);
  s.n = normalize(lerp(normalize(nw), n, far));
  sf = lerp(sf, meanSf, far);
  s.rough = clamp(sf.r, 0.3, 1.0);
  s.ao = lerp(1.0, sf.b, 0.8);
  s.height = sf.g;
  return s;
}

// Where a triangle's corners are different materials, the two strongest
// there blend, by their weights and by height: the higher surface (the
// stones in the dirt) shows through first, as a real edge would look.
// Plus a broad, faint variation in brightness so big areas don't look
// stamped out.
Surface blendedMaterial(float4 wa, float3 wb, float3 p, Grads g, float3 n, float3 tint, float dist, float4 floorIn) {
  float wts[7] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z};
  // Bare earth (Dirt, wb.x) meets what's round it raggedly: worn through
  // in places, grown over in others, the edge wandering across the whole
  // width over which it fades (a trail's fringe, half a metre and more),
  // not along its middle (Andy, 2026-12-08: the trail looked "drawn or
  // cut into the terrain with quite a hard line").
  [branch] if (wb.x > 0.02 && wb.x < 0.98) {
    const float jag = noise2(p.xz * 1.9 + 5.0) * 0.55 + noise2(p.xz * 5.7 + 1.0) * 0.3 + noise2(p.xz * 17.0 + 3.0) * 0.15 - 0.5;
    wts[4] = saturate(wts[4] + jag * 1.1 * saturate(wb.x * (1.0 - wb.x) * 5.0));
  }
  uint i0 = 0, i1 = 0;
  float w0 = -1.0, w1 = -1.0;
  [unroll] for (uint k = 0; k < 7; k++) {
    float wk = wts[k];
    if (wk > w0) {
      w1 = w0, i1 = i0;
      w0 = wk, i0 = k;
    } else if (wk > w1) {
      w1 = wk, i1 = k;
    }
  }
  // No patches up to a trail's worn line (Dirt, wb.x): leaf litter laid
  // over it hid the trail altogether (Xbox, Autumn woods).
  // (Raggedly: the litter thins out towards the trail in drifts, not
  // along an even line.)
  const float patchMul = 1.0 - saturate(wb.x * 2.5 + (noise2(p.xz * 1.3 + 11.0) - 0.5) * 0.7 * saturate(wb.x * 4.0));
  Surface s = material(i0, p, g, n, tint, dist, i0 == 4 ? 1.0 : patchMul, floorIn);
  // (The second shows only where its height, 1 at most, comes within 0.25
  // of the first's: where it can't, it isn't read.)
#ifndef THING_PASS  // (one photo to a triangle there: MeshLook)
  [branch] if (w1 > 0.02 && (1.0 + w1 > s.height + w0 - 0.25 || everyRead())) {
    Surface t = material(i1, p, g, n, tint, dist, i1 == 4 ? 1.0 : patchMul, floorIn);
    float top = max(s.height + w0, t.height + w1) - 0.25;
    float b0 = max(s.height + w0 - top, 0.0), b1 = max(t.height + w1 - top, 0.0);
    float k1 = b1 / max(b0 + b1, 1e-4);
    s.albedo = lerp(s.albedo, t.albedo, k1);
    s.n = normalize(lerp(s.n, t.n, k1));
    s.rough = lerp(s.rough, t.rough, k1);
    s.ao = lerp(s.ao, t.ao, k1);
    s.height = lerp(s.height, t.height, k1);
  }
#endif
  // Broad, soft variation so a field or a slope isn't one even colour:
  // lighter and darker in patches of tens of metres, and on grass (layer
  // 3, wa.w) lusher and drier patches as a real meadow has.
  float macro = noise2(p.xz / 23.0) * 0.6 + noise2(p.xz / 71.0) * 0.4;
  float fade = 1.0 - smoothstep(300.0, 700.0, dist);
  s.albedo *= lerp(1.0, 0.8 + 0.4 * macro, fade);
  float lush = noise2(p.xz / 41.0 + 17.0) * 0.7 + noise2(p.xz / 9.0 + 5.0) * 0.3;
  float3 hue = lerp(float3(1.06, 1.02, 0.86), float3(0.92, 1.03, 1.02), lush);
  s.albedo *= lerp(float3(1, 1, 1), hue, saturate(wa.w) * fade);
  return s;
}

// The sun's specular, GGX with Smith visibility, in this shader's units
// (light is sunColor * n.l, with no 1/pi on the diffuse side).
float3 sunSpecular(float3 n, float3 v, float3 l, float rough) {
  float3 h = normalize(v + l);
  float ndl = saturate(dot(n, l)), ndv = max(dot(n, v), 1e-3), ndh = saturate(dot(n, h)), vdh = saturate(dot(v, h));
  float a = rough * rough, a2 = a * a;
  float d = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * d * d);
  float vis = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2) + 1e-5);
  float F = 0.04 + 0.96 * pow(1.0 - vdh, 5.0);
  return D * vis * F * PI * ndl;
}

float3 toLinear(float3 c) { return pow(c, 2.2); }

// How much more or less of the sun a rough surface gives back this way than
// an even matt one: Oren and Nayar's model in Fujii's form, as fitted by
// Portsmouth, Kutz and Hill (EON, 2024), its second bounces put back by a
// share of the colour. Towards the sun's side brighter, against it darker.
float roughLay(float3 n, float3 v, float ndl, float rough, float3 albedo) {
  const float r = frontRain.w * 0.8 * saturate((rough - 0.35) / 0.5);
  const float ndv = saturate(dot(n, v)), s = dot(sunDir, v) - ndl * ndv;
  const float lay = 1.0 + r * (s > 0.0 ? s / max(max(ndl, ndv), 0.05) : s);
  return lay / (1.0 + 0.288 * r * (1.0 - dot(albedo, float3(0.2126, 0.7152, 0.0722))));
}
static float snowHere = 0.0;  // how much of the land here is snow (main sets it; lit() gives it its sparkle)
// Snow's sparkle: a crystal in each small square of it, lying its own way,
// flashes when it mirrors the sun to the eye. The squares are kept about
// two pixels wide, from 8 mm up, so the flashes stay single points.
float snowGlints(float3 world, float3 n, float3 v, float dist) {
  const float level = max(log2(max(dist, 0.5) * 0.25), 0.0), lod = floor(level);
  const float2 q = (world.xz + world.y * 0.37) / (0.008 * exp2(lod));
  const float2 cell = floor(q) + lod * 37.0;
  const float a = hash21(cell), b = hash21(cell + 19.7), c = hash21(cell + 51.3);
  const float3 lies = normalize(n + float3(a - 0.5, 0.0, b - 0.5) * 1.5);
  const float flash = smoothstep(0.993, 0.9995, dot(lies, normalize(v + sunDir)));
  const float2 at = frac(q) - 0.5;
  // (Fading as the squares are about to double, and far off.)
  return flash * (0.3 + 0.7 * c) * saturate(1.5 - 4.0 * dot(at, at)) * (1.0 - 0.5 * frac(level)) * (1.0 - smoothstep(25.0, 60.0, dist));
}
static float mossNap = 0.0;  // how much of a boulder's skin here is moss (boulderSkin sets it; lit() gives it a nap)

// The boulders' skin (core/light.h GroundLook rockMoss, rockLichen; rocks,
// mossCol in world.hlsli). A model under the rock photo that isn't land
// (whose texture coordinates carry 2 + its height above the water) is a
// stone set on the land. On the photo-scanned boulders (tools/rocks/
// build_boulders.py) each vertex carries, in its texture coordinates, how
// open to the sky the scan was there (u: 0 in a cleft, 1 on an open face)
// and -(1 + its height up the stone, 0..1) (v); the far stand-ins carry
// neither, and get the moss and lichen only.
// As in the photos of the Dartmoor woods: moss over the tops and down the
// sides, thickest where it's damp and shaded and in the clefts, the bare
// faces between spotted with crusts of pale lichen; the stone darker and
// damp where it goes into the ground, soil and old leaves banked against
// its foot.
// Noise over a stone's surface, the same in every direction: three 2D
// noises on the three planes, so no direction leaves it unchanged. (The
// old ones, noise2(p.xz * a + p.y * b), are constant along one slanted
// line through the world, and on a face lying along it they drew long
// parallel bands: the moor boulder's moss came out in diagonal zebra
// stripes, Xbox f08dc17.) The mean of three is flatter than one noise:
// spread back out round its middle.
float stoneNoise(float3 p, float f, float seed) {
  float n = noise2(p.xz * f + seed) + noise2(p.xy * f + seed + 17.3) + noise2(p.zy * f + seed + 41.7);
  return saturate((n / 3.0 - 0.5) * 1.7 + 0.5);
}
// How much moss is on a stone there: on what faces up, more in the clefts
// (open, 0..1) and at its foot (h, its height up the stone), ragged by br.
float stoneMoss(float up, float br, float open, float h) {
  const float c = up + (br - 0.5) * 0.9 + (1.0 - open) * 0.35 + 0.12 * (1.0 - smoothstep(0.0, 0.25, h));
  const float t = lerp(1.1, -0.45, rocks.x);
  return smoothstep(t - 0.12, t + 0.12, c);
}
void boulderSkin(inout Surface s, VOut i, Grads g, float3 geomN, float dist) {
  const bool scanned = i.uv.y < -0.5;
  const float h = scanned ? saturate(-i.uv.y - 1.0) : 0.5;
  const float open = scanned ? smoothstep(0.35, 0.95, i.uv.x) : 1.0;
  const float3 p = i.world;
  // Breaking it up, in three sizes, the same all over the stone (by its
  // place in the world, so the pattern doesn't stretch over the turns).
  const float nA = stoneNoise(p, 1.6, 0.0);
  const float nB = stoneNoise(p, 4.3, 7.0);
  const float nC = stoneNoise(p, 11.0, 3.0);
  const float br = nA * 0.55 + nB * 0.3 + nC * 0.15;
  // The stone itself grey: the rock photos keep some of their own colour,
  // and on a boulder the red-brown streaks of the granite scan read as
  // marble (CI stills). Dartmoor granite is grey with pale feldspar.
  const float lum = dot(s.albedo, float3(0.3, 0.55, 0.15));
  s.albedo = lerp(s.albedo, lum * float3(1.0, 0.99, 0.95), 0.7);
  // The cavities the scan's occlusion found: darker, and the light kept out.
  s.albedo *= lerp(0.62, 1.0, open);
  s.ao *= lerp(0.5, 1.0, open);
  // Moss: on what faces up, more in the clefts, ragged at its edge.
  float moss = 0.0;
  const bool snowy = frac(rocks.z) > 0.25;  // (deep winter: snow on its tops, not moss; renderer.cpp)
  [branch] if (rocks.x > 0.0) {
    moss = stoneMoss(geomN.y, br, open, scanned ? h : 1.0);
  }
  [branch] if (moss > 0.01) {
    const uint layer = uint(rocks.z);
    float3 a, sf, nw, mean, meanSf;
    layerMean(layer, mean, meanSf);
    photo(layer, p, g, s.n, 0.45, dist, a, sf, nw);
    const float3 want = toLinear(mossCol.rgb);
    a *= lerp(1.0, clamp(want / max(mean, 0.01), 0.0, 4.0), mossCol.w);
    // (Cushions: fresh on the tops of the clumps, darker and browner
    // between them and thinner at the edges, not one even coat.)
    const float clump = stoneNoise(p, 7.0, 21.0) * 0.6 + nC * 0.4;
    [branch] if (!snowy) {
      a *= lerp(float3(0.62, 0.6, 0.5), float3(1.0, 1.0, 0.95), smoothstep(0.25, 0.75, clump));
      a *= lerp(float3(0.85, 0.8, 0.72), float3(1.0, 1.0, 1.0), smoothstep(0.2, 0.9, moss * (0.6 + 0.6 * nB)));
    }
    const float far = smoothstep(150.0, 700.0, dist);
    a = lerp(a, want, far);
    s.albedo = lerp(s.albedo, a, moss);
    // (A cushion: its own bumps, over a rounder surface than the stone's.)
    s.n = normalize(lerp(s.n, normalize(lerp(geomN, normalize(nw), 0.6)), moss));
    s.rough = lerp(s.rough, snowy ? 0.75 : 0.92, moss);
    mossNap = snowy ? 0.0 : moss;
    s.ao = lerp(s.ao, s.ao * lerp(1.0, sf.b, 0.6), moss);
  }
  // Lichen: pale crusts in rounded spots on the bare faces, some of them yellow.
  [branch] if (rocks.y > 0.0 && moss < 0.99) {
    // (Small crusts a few centimetres across, gathered in colonies, not
    // big even blotches: at 15 cm across with hard edges the moor
    // boulder read as camouflage, Xbox a16256c.)
    const float spots = stoneNoise(p, 19.0, 11.0) * 0.75 + nC * 0.25;
    const float colony = smoothstep(0.35, 0.75, stoneNoise(p, 2.6, 29.0) + rocks.y * 0.2);
    const float l = smoothstep(0.56, 0.66, spots) * colony * rocks.y * (1.0 - moss) * (0.45 + 0.55 * saturate(geomN.y + 0.6));
    const float3 crust = lerp(float3(0.52, 0.55, 0.47), float3(0.55, 0.47, 0.14), smoothstep(0.55, 0.75, nA) * 0.7);
    s.albedo = lerp(s.albedo, crust, l * 0.75);
  }
  // Its foot: damp and darker, soil and old leaves banked against it.
  [branch] if (scanned) {
    const float damp = 1.0 - smoothstep(0.0, 0.3, h);
    s.albedo *= lerp(1.0, 0.7, damp);
    const float soil = 1.0 - smoothstep(0.0, 0.11, h + (br - 0.5) * 0.12);
    // (In deep winter, snow banked against it, not soil.)
    const float3 bank = snowy ? toLinear(mossCol.rgb) * (0.9 + 0.15 * nC) : float3(0.075, 0.058, 0.04) * (0.8 + 0.5 * nC);
    s.albedo = lerp(s.albedo, bank, soil * 0.75);
    s.rough = lerp(s.rough, 0.95, soil);
  }
}

// Which texel of a far tree's impostor this pixel shows: of the frames
// either side of the bearing it's seen from, and of the rows either side of
// its height, one each by a dither weighted to the nearer (the
// antialiasing blends them), so a single read of each array.
static const float2 kImpScale = float2(1.0 / kImpAzimuths, 1.0 / kImpRows);
float3 impostorTexel(VOut i) {
  float2 q = floor(i.pos.xy);
  float d0 = frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
  float d1 = frac(52.9829189 * frac(dot(q + 17.0, float2(0.00583715, 0.06711056))));
  float az = fmod(floor(i.matA.x + d0), kImpAzimuths);
  float row = min(floor(i.matA.y + d1), kImpRows - 1.0);
  return float3(impostorUv(i.uv, az, row), i.matA.z);
}

// A textured plant: its own normal, bent by its normal map in a frame made
// from the derivatives (no tangents needed), and its photo keyed to the
// vertex colour as the land's are (so a tint or a biome's palette still
// shows). trans: how much sun comes through it from behind.
#include "bark.hlsli"

// The full-size bark's picture (bark.hlsli): its colour scaled to the
// strip's, its normal, roughness and occlusion, at where the relief's ray
// met it.
struct Bark {
  float3 albedo;  // linear, before the plant's tint
  float3 n;
  float rough, ao;
};
Bark barkMaterial(int strip, float2 uv, float2 duvx, float2 duvy, Grads g, float3 n, float3 toCam, float dist) {
  BarkMap m = barkMap(strip, uv, duvx, duvy, g.dx, g.dy, n);
  barkMarch(m, n, toCam, dist, false);  // (where the ray leaves the limb, the pre-pass has cut the pixel)
  uint kp = asuint(m.p.w);
  float3 k = exp2(float3(kp & 1023, (kp >> 10) & 1023, (kp >> 20) & 1023) * (8.0 / 1023.0) - 4.0);  // (top 2 bits: wraps)
  float layer = m.p.x;
  Bark b;
  b.albedo = albedoTex.SampleGrad(aniso, float3(m.suv, layer), m.dsx, m.dsy).rgb;
  if (m.p.y < 0.0) b.albedo = dot(b.albedo, float3(0.2126, 0.7152, 0.0722));
  b.albedo = min(b.albedo * k, 0.85);  // (a dark scan brought up to pale bark: no glowing highlights)
  float3 sf = surfaceTex.SampleGrad(aniso, float3(m.suv, layer), m.dsx, m.dsy).rgb;
  float3 tn = unpackNormal(normalTex.SampleGrad(aniso, float3(m.suv, layer), m.dsx, m.dsy).xy);
  // (gu, gv are the frame's tangent and bitangent up to their lengths.)
  float inv = rsqrt(max(max(dot(m.gu, m.gu), dot(m.gv, m.gv)), 1e-20));
  b.n = normalize(tn.x * m.gu * inv + tn.y * m.gv * inv + tn.z * n);
  b.rough = clamp(sf.r, 0.5, 1.0);
  b.ao = sf.b;
  return b;
}

Surface plantMaterial(VOut i, float4 pa, Grads g, float3 tint, float2 duvx, float2 duvy, float3 toCam, float dist, out float trans) {
  Surface s;
  uint layer = plantSlot(i.mat - kPlantMaterial);  // (its slot in the plant arrays)
  // (The cards' normals are bent out from the plant's middle, so both
  // sides of a card shade as the clump would: they're used as they are.)
  float3 n = normalize(i.nrm);
  // The atlas's mean colour, which its vertices' colour (the model's base
  // colour, tools/plants) is a tint against: the whole of its smallest mip
  // (4 x 4), weighted by how much of each part is leaf or bark. (One sample
  // at the middle took only the middle four texels, mostly leaf: greener
  // than the true mean, so every plant came out pushed towards purple, the
  // bark most of all.)
  float3 mean = 0.5;
  [branch] if (meanOff < 0.5) {
    float4 m0 = plantAlbedo.SampleLevel(aniso, float3(0.25, 0.25, layer), 16);
    float4 m1 = plantAlbedo.SampleLevel(aniso, float3(0.75, 0.25, layer), 16);
    float4 m2 = plantAlbedo.SampleLevel(aniso, float3(0.25, 0.75, layer), 16);
    float4 m3 = plantAlbedo.SampleLevel(aniso, float3(0.75, 0.75, layer), 16);
    mean = (m0.rgb * m0.a + m1.rgb * m1.a + m2.rgb * m2.a + m3.rgb * m3.a) / max(m0.a + m1.a + m2.a + m3.a, 1e-3);
  }
  s.albedo = pa.rgb * clamp(tint / max(mean, 0.01), 0.0, 4.0);
  float3 sf = plantSurface.SampleGrad(aniso, float3(i.uv, layer), duvx, duvy).rgb;
  float2 nx = plantNormal.SampleGrad(aniso, float3(i.uv, layer), duvx, duvy).xy;
  float3 tn = unpackNormal(nx);
  float3 dp2perp = cross(g.dy, n), dp1perp = cross(n, g.dx);
  float3 t = dp2perp * duvx.x + dp1perp * duvy.x;
  float3 b = dp2perp * duvx.y + dp1perp * duvy.y;
  float inv = rsqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
  s.n = normalize(tn.x * t * inv + tn.y * b * inv + tn.z * n);
  s.rough = clamp(sf.r, 0.35, 1.0);
  s.ao = lerp(1.0, sf.b, 0.8);
  s.height = 0.0;
  trans = sf.g;
  // Bark close by: the full-size scan, fading in over the strip.
  [branch] if (dist < kBarkFar && materials > 0.5) {
    int strip = barkStrip(i.mat - kPlantMaterial, i.uv);
    [branch] if (strip >= 0) {
      Bark b = barkMaterial(strip, i.uv, duvx, duvy, g, n, toCam, dist);
      float w = 1.0 - smoothstep(kBarkNear, kBarkFar, dist);
      s.albedo = lerp(s.albedo, b.albedo * clamp(tint / max(mean, 0.01), 0.0, 4.0), w);
      s.n = normalize(lerp(s.n, b.n, w));
      s.rough = lerp(s.rough, b.rough, w);
      s.ao = lerp(s.ao, lerp(1.0, b.ao, 0.8), w);
    }
  }
  return s;
}

// The sky looking along d (unit; up from the horizon at least), by day:
// the table, greyed under cloud as sky_ps greys it.
float3 skyAlong(float3 d) {
  d = normalize(float3(d.x, max(d.y, 0.01), d.z));
  float3 s = skyLut.SampleLevel(aniso, lutUv(d, sunAz), 0).rgb * skyScale;
  float grey = dot(s, float3(0.2126, 0.7152, 0.0722));
  return lerp(s, grey * float3(0.93, 0.97, 1.0) * (1.0 - 0.3 * weather.x), weather.x * 0.85);
}
// The haze's colour: the sky's own, looking the same way (just above the
// horizon for anything below it), so the land fades into the sky behind
// it. By night, the biome's horizon colour.
float3 hazeColour(float3 world) {
  if (night > 0.5) return untoneCurve(toLinear(fogColor), lightLook.y);
  return skyAlong(normalize(world - camPos));
}

// Rain falling into standing water: rings spreading from where each drop
// lands, two layers of drops a third of a metre apart. Returns how much to
// tilt the water's normal (x, z).
float2 rainRings(float2 p, float t) {
  float2 tilt = 0.0;
  [unroll] for (int k = 0; k < 2; k++) {
    float2 q = p * 3.0 + float2(17.3, 5.1) * k;
    float2 cell = floor(q), f = frac(q);
    float2 at = float2(hash21(cell + 3.7), hash21(cell + 9.1)) * 0.6 + 0.2;
    float phase = frac(t * 1.3 + hash21(cell + 1.3 * k));
    float2 dv = f - at;
    float r = length(dv);
    float w = r - phase * 0.45;
    float amp = (1.0 - phase) * exp(-w * w * 900.0);
    tilt += dv / (r + 1e-3) * amp * sin(w * 140.0);
  }
  return tilt;
}

// How much haze: the air between the camera and the point (aerial
// perspective), and all of it towards the edge of the land. The air's
// haze thins with height (by e every kHazeHeight metres), so a valley far
// below fills with it while a peak standing above the camera stays
// clearer; along the ray it's taken at its mean over the climb. It builds
// as 1 - e^-depth from half fogStart, about 0.8 at fogEnd at the camera's
// own height, and keeps on towards 1 beyond (no cap: what's very far off
// is the sky's colour, not a pale ghost of its own).
static const float kHazeHeight = 1400.0;
float haze(float3 world) {
  float3 v = world - camPos;
  float d = length(v);
  float x = v.y / kHazeHeight;
  float mean = abs(x) > 1e-3 ? (1.0 - exp(-x)) / x : 1.0;
  // fogStart and fogEnd are the air's at the ground (mistAt.w): from high
  // above it (the overview, kilometres up) the camera sits in thin air, and
  // taking it as the ground's thickness there filled the whole view with
  // haze (Xbox 0.1.454.56, Rotorua: a grey sheet over the forest).
  mean *= exp(-max(camPos.y - mistAt.w, 0.0) / kHazeHeight);
  float start = fogStart * 0.5;
  float depth = max(d - start, 0.0) * (1.6 / max(fogEnd - start, 1.0)) * clamp(mean, 0.3, 2.5);
  float nearH = 1.0 - exp(-depth);
  float farH = smoothstep(horizon.z, horizon.w, length(world.xz - horizon.xy));
  return max(nearH, farH);
}

// How much of a point the weather's mist hides, 0..1 (clouds.hlsli
// mistOptical). It lies thicker and thinner in drifts a few hundred metres
// across, drifting slowly.
float mistFog(float3 world) {
  float fog = 0.0;
  [branch] if (weather.w > 0.0) {
    float drift = 0.65 + 0.7 * noise2(world.xz / 260.0 + time * 0.004);
    const float d = length(world - camPos);
    float tau = mistOptical(camPos.y, world.y, d, weather.w * drift, mistAt.x, mistAt.y);
    // (The volumetric fog holds the mist out to its reach: only beyond it here.)
    [branch] if (fogVol.x > 0.0) {
      const float nearD = min(d, fogVol.x);
      tau = max(tau - mistOptical(camPos.y, camPos.y + (world.y - camPos.y) * nearD / max(d, 1e-3), nearD, weather.w * drift, mistAt.x, mistAt.y), 0.0);
    }
    fog = 1.0 - exp(-tau);
  }
  return fog;
}
// Where in each of its steps throughAir samples a front's rain: main sets
// it, different by pixel and frame. (All at one place, the few samples of a
// line along the rain's edge drew upright stripes over the sea: 61d38cf.)
static float shaftAt = 0.5;
// The haze, then the mist, over col; keep: how much of the point is left.
float3 throughAir(float3 col, float3 world, out float keep) {
  float hz = haze(world);
  // Under a shower's volumetric clouds the air is lit only by what gets
  // through them: as dim as the low sky behind the hills (the sky's own
  // haze and veil go darker there too; CI shots c1fde0f measured the hills
  // 1.7 times the sky's light at 0.56), or the hills stand out pale.
  float dim = cloudLook0.x > 0.0 ? lerp(1.0, 0.12, weather.z) : 1.0;
  float3 airCol = hazeColour(world) * dim;
  // (Hills with a front's rain behind them: the air in front of them is
  // lit by that dark sky, not a bright one, or they stand out pale against
  // it; build server c5824df.)
  [branch] if (cloudFront.w > 0.0 && hz > 0.02) {
    const float3 v = normalize(world - camPos);
    const float4 far = cloudShafts(float3(camPos.x, 0.0, camPos.z), v, 25000.0, sunDir, sunColor, skyColor, cloudSky(), shaftAt);
    airCol = airCol * lerp(1.0, far.a, 0.85) + far.rgb * 0.85;
  }
  col = lerp(col, airCol, hz);
  float mf = mistFog(world);
  [branch] if (mf > 0.0) col = lerp(col, mistLight(normalize(world - camPos), sunDir, sunColor * mistAt.z, skyColor) * dim, mf);
  keep = (1.0 - hz) * (1.0 - mf);
  // A front's rain hanging between here and there, and the bow in it. (Not
  // for what is near: its own drops are composite_cs's.)
  [branch] if (cloudFront.w > 0.0) {
    const float3 v = world - camPos;
    const float d = length(v);
    [branch] if (d > 250.0) {
      const float4 rc = cloudShafts(float3(camPos.x, 0.0, camPos.z), v / d, d, sunDir, sunColor, skyColor, cloudSky(), shaftAt);
      const float in_ = smoothstep(250.0, 600.0, d);
      col = lerp(col, col * rc.a + rc.rgb, in_);
      keep *= lerp(1.0, rc.a, in_);
    }
  }
  return col;
}


// One shadow map's read at uv for depth z: 3 x 3 with the hardware's own
// filtering on each read (so 4 depths each), or 2 x 2 (pcfLite).
float mapLit(int c, float2 uv, float z) {
  float lit = 0.0;
  [branch] if (pcfLite > 0.5) {
    [unroll] for (int k = 0; k < 4; k++)
      lit += shadowMap.SampleCmpLevelZero(shadowCmp, float3(uv + float2(k & 1 ? 1.0 : -1.0, k & 2 ? 1.0 : -1.0) * shadowTexel * 1.1, c), z);
    return lit * 0.25;
  }
  [unroll] for (int x = -1; x <= 1; x++)
    [unroll] for (int y = -1; y <= 1; y++)
      lit += shadowMap.SampleCmpLevelZero(shadowCmp, float3(uv + float2(x, y) * shadowTexel * 1.5, c), z);
  return lit / 9.0;
}

#ifndef IMPOSTOR_PASS
// Shadows that soften with distance (core/lighting.h gSoftShadows; pcfLite
// below 0: minus the sun's size, 1 the real one's). The sun is half a degree
// wide, so a shadow's edge is as wide as what casts it is far off times that:
// crisp at a trunk's foot, soft from the branches high above. First how far
// off what shades here is, on average, over the widest edge there could be;
// then the map read over a disc of that width. Both on a spiral turned by
// pixel and frame, which the antialiasing blends. n's plane is followed
// across the disc, so a wide one doesn't shade the ground with itself.
static const float kSunHalf = 0.00465;  // tan of half the sun's width
static const float kSoftFar = 45.0;     // the farthest caster looked for (m)
static const float kSoftLeast = 1.25, kSoftMost = 14.0;  // the disc's radius, in texels
static const float kOneEdge = 2.2;  // and with the switch off: one width for all, about mapLit's
// The two spirals, over a disc of radius 1. (Loops over tables, not unrolled:
// the first version, copied out for each map, cost the Xbox 8 ms in the woods
// even switched off.)
static const float2 kLook[8] = {
  float2(0.2500, 0.0000), float2(-0.3193, 0.2925), float2(0.0489, -0.5569), float2(0.4024, 0.5249),
  float2(-0.7385, -0.1306), float2(0.6996, -0.4450), float2(-0.2340, 0.8705), float2(-0.4463, -0.8593),
};
static const float2 kDisc[12] = {
  float2(0.2041, 0.0000), float2(-0.2607, 0.2388), float2(0.0399, -0.4547), float2(0.3286, 0.4286),
  float2(-0.6030, -0.1067), float2(0.5712, -0.3634), float2(-0.1911, 0.7107), float2(-0.3644, -0.7016),
  float2(0.7906, 0.2887), float2(-0.8224, 0.3395), float2(0.3965, -0.8472), float2(0.2930, 0.9341),
};
float2 turned(float2 e, float2 turn) { return float2(e.x * turn.x - e.y * turn.y, e.x * turn.y + e.y * turn.x); }
float softLit(int c, float2 uv, float z, float3 n, float dither) {
  const float texel = cascadeTexel[c];
  const float perM = max(-pcfLite, 0.0) * kSunHalf / texel;  // the disc's radius in texels, for each metre to the caster
  const float least = pcfLite < 0.0 ? kSoftLeast : kOneEdge;
  float2 turn;
  sincos(dither * 6.2831853, turn.y, turn.x);
  // The plane's depth, a texel along the map's u and v.
  const float2 lean = clamp(float2(-dot(n, normalize(cascadeVP[c][0].xyz)), dot(n, normalize(cascadeVP[c][1].xyz))) / max(dot(n, sunDir), 0.1), -3.0, 3.0);
  const float2 dz = -lean * texel * cascadeBias[c];
  const float look = clamp(kSoftFar * perM, 2.0, kSoftMost);
  float far = 0.0, hits = 0.0;
  [loop] for (int i = 0; i < 8; i++) {
    const float2 o = turned(kLook[i], turn) * look;
    const float d = z + dot(o, dz) - shadowMap.SampleLevel(linearWrap, float3(uv + o * shadowTexel, c), 0);
    [flatten] if (d > 0.0) far += d, hits += 1.0;
  }
  float lit = 12.0;
  [branch] if (hits > 0.5) {
    const float r = clamp(far / hits / max(cascadeBias[c], 1e-9) * perM, least, kSoftMost);
    lit = 0.0;
    [loop] for (int k = 0; k < 12; k++) {
      const float2 o = turned(kDisc[k], turn) * r;
      lit += shadowMap.SampleCmpLevelZero(shadowCmp, float3(uv + o * shadowTexel, c), z + dot(o, dz));
    }
  }
  return lit / 12.0;
}
#endif

// The rider's own shadow (slice 3, its first riderUv of the width): 1
// outside it.
float riderLit(float3 world, float3 n, float slope) {
  float texel = cascadeTexel[3];
  [branch] if (texel <= 0.0) return 1.0;
  float4 lp = mul(cascadeVP[3], float4(world + n * texel * 1.5, 1.0));
  float3 ndc = lp.xyz / lp.w;
  [branch] if (max(abs(ndc.x), abs(ndc.y)) >= 0.97 || ndc.z >= 1.0) return 1.0;
  float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * riderUv;
  return mapLit(3, uv, ndc.z - cascadeBias[3] * texel * (1.0 + 3.0 * slope));
}

// How lit by the sun a point is, 0..1, from the first shadow map that
// holds it: the near one, the middle one, else the whole block's; and the
// rider's. Near a map's edge the next map takes over, dithered by pixel,
// so there's no line where they meet (with lightLook.z, a new dither each
// frame, which the antialiasing blends: a fixed one crawled over the land
// as the view moved); and past the far map's own edge the shadows fade
// out rather than stopping at a line.
// blocker: how far towards the sun what shades it is (m; 0 lit or unknown).
float shadowDither(float2 pixel) {
  pixel += 5.588238 * lightLook.w * lightLook.z;
  return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}
// How much of the far map's shadow is kept at a point edge (uv) in from its side.
float farMapKeep(int c, float edge) { return c == 2 && lightLook.z > 0.5 ? saturate(edge / 0.12) : 1.0; }
float shadowFrom(float3 world, float3 n, float2 pixel, out float blocker) {
  blocker = 0.0;
  float slope = saturate(1.0 - dot(n, sunDir));
  float dither = shadowDither(pixel);
#ifdef IMPOSTOR_PASS
  // (Far trees: never in the rider's shadow.)
  const float rider = 1.0;
#else
  float rider = riderLit(world, n, slope);
#endif
  // Which map, and where in it. (Found first and read once below: the filters
  // copied out for each map made a shader that the build server's WARP drew
  // in wrong colours.)
  int at = -1;
  float2 uvAt = 0.0;
  float zAt = 0.0, edgeAt = 0.0;
  [unroll] for (int c = 0; c < 3; c++) {
    float texel = cascadeTexel[c];
    if (at >= 0 || texel <= 0.0) continue;
    // A texel's push along the normal, and the depth bias in texels.
    float3 p = world + n * texel * 1.5;
    float4 lp = mul(cascadeVP[c], float4(p, 1.0));
    float3 ndc = lp.xyz / lp.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (edge <= 0.0 || ndc.z >= 1.0) continue;
    if (c < 2 && edge < 0.06 && dither > edge / 0.06) continue;
    at = c, uvAt = uv, edgeAt = edge;
    zAt = ndc.z - cascadeBias[c] * texel * (1.0 + 3.0 * slope);
  }
  float lit = 1.0;
  [branch] if (at >= 0) {
#ifdef IMPOSTOR_PASS
    lit = mapLit(at, uvAt, zAt);
#else
    lit = softLit(at, uvAt, zAt, n, dither);
#endif
    [branch] if (lit < 0.999) blocker = max(zAt - shadowMap.SampleLevel(linearWrap, float3(uvAt, at), 0), 0.0) / max(cascadeBias[at], 1e-9);
    lit = lerp(1.0, lit, farMapKeep(at, edgeAt));
  }
  return min(lit, rider);
}
float shadow(float3 world, float3 n, float2 pixel) {
  float blocker;
  return shadowFrom(world, n, pixel, blocker);
}

// Sun flecks: under a wood, the sun comes through the gaps between the
// leaves high overhead as small soft spots of nearly full sunlight, each
// a pinhole picture of the sun (round, wider the higher the gap: the
// sun's half a degree times its height, plus the gap's own size), so
// long ovals on the ground when the sun is low. The shadow maps hold the
// crowns' outlines, not every gap in them, so where a point is shaded by
// something well above it, in the canopy, the gaps' light is added from
// a pattern laid across the sun's beam (it lands on the ground and the
// trunks stretched as real light does), stirring in the wind. dens: how
// open the canopy is. Returns how much sun the gaps let through, 0..1.
float2 turned(float2 q, float a) {
  float c = cos(a), s = sin(a);
  return float2(c * q.x - s * q.y, s * q.x + c * q.y);
}
float sunFlecks(float3 p, float blocker, float dens, float dist, float pixelM) {
  float3 u = normalize(cross(sunDir, abs(sunDir.y) < 0.95 ? float3(0, 1, 0) : float3(1, 0, 0)));
  float3 v = cross(sunDir, u);
  float2 q = float2(dot(p, u), dot(p, v));
  // As in Andy's photos of a path under trees (project files
  // gi/reference): small ragged spots, gathered in drifts where the crowns
  // are thinner, almost none between. The sun gets through only where the
  // gaps in several layers of leaves line up: three layers here, each its
  // own pattern of gaps (noise, turned so no grid lines up), each moved
  // whole by the wind. So flecks come and go as the layers slide over
  // each other, as they do under real trees, rather than one canopy
  // stretching (Andy: "multiple canopies moving over each other"). The
  // wind is the trees' own (world.hlsli swayedAt), taken where the leaves
  // are, up the sun's beam (blocker metres, a layer a little above and
  // below): so the flecks move with the crowns' shadows, not on their own.
  float drift = noise2(turned(q, 0.5) * 0.45) * 0.7 + noise2(turned(q, 1.1) * 1.3 + 9.0) * 0.3;
  float local = smoothstep(0.3, 0.75, drift) * saturate(dens * 2.5);
  float gap = 0.34 + 0.2 * local;  // how open each layer is
  float got = smoothstep(0.05, 0.3, local);
  // (scale per metre, turn, how far up the beam of the shade's distance, how much it sways (swayedAt's 1 - alpha))
  // Soft edges (Andy: "the speckles are quite hard"): each fleck is an
  // image of the sun's disc (0.53 deg) through a gap, so its rim blurs by
  // about 1 cm per metre the leaves are up the beam: a wide ramp at the
  // gap's edge, wider the higher the crown.
  float soft = clamp(0.1 + blocker * 0.006, 0.12, 0.24);
  const float4 layer[3] = {float4(7.0, 0.3, 0.85, 0.7), float4(11.0, 1.9, 1.0, 0.9), float4(4.5, 3.7, 1.15, 0.55)};
  // (One gust for the three layers: they are a few metres apart.)
  const bool one = oneWind();
  const float3 crown = p + sunDir * blocker;
  const float blows = one ? windOver(crown.xz, time) : 0.0;
  [unroll] for (int i = 0; i < 3; i++) {
    float4 L = layer[i];
    float3 leaves = p + sunDir * blocker * L.z;
    float2 wind = L.w * 0.22 * float2(sin(time * 1.5 + leaves.x * 0.31 + leaves.z * 0.17),
                                      cos(time * 1.2 + leaves.z * 0.27 + leaves.x * 0.11));
    if (one) wind = L.w * crownSway(leaves, blows, time);
    // (Leaves moved across, (x, z): their shadow moves the same across the
    // ground; in the pattern's plane, across the beam, by that.)
    float2 off = -float2(dot(float3(wind.x, 0, wind.y), u), dot(float3(wind.x, 0, wind.y), v));
    float2 at = q + off;
    float n = noise2(turned(at, L.y) * L.x + i * 13.1) * 0.7 + noise2(turned(at, L.y + 0.8) * L.x * 2.3 + i * 5.7) * 0.3;
    got *= smoothstep(1.0 - gap - soft, 1.0 - gap + soft, n);
  }
  // Further off, too fine to draw: their mean, in the same drifts.
  float mean = local * 0.08;
  return lerp(got, mean, smoothstep(14.0, 30.0, dist));
}

// How much of the sky the canopy overhead hides from p (0..1), and the
// light that comes down through it instead: the leaves' colour, lit by
// the sun from above (some through them, more scattered off them) and by
// the sky. Under a wood the shade loses the blue of an open sky and turns
// green and dim, as it does in a real one; the crowns' own lower leaves
// a little too, and the ground round a lone tree a little. Only below
// the tops (a point above the canopy sees the sky), and fading out
// towards the map's edges (it covers ~100 m round the rider).
float canopyShade(float3 p, out float3 light) {
  light = 0;
  [branch] if (canopyAt.w <= 0.0) return 0.0;
  float2 uv = (p.xz - canopyAt.xy) * canopyAt.z;
  float edge = saturate(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * 8.0);
  [branch] if (edge <= 0.0) return 0.0;
  float4 m = canopyMap.SampleLevel(linearWrap, uv, 0);
  float top = canopyTop.SampleLevel(linearWrap, uv, 0);
  float below = saturate((top - p.y - 0.5) / 5.0);
  float cover = m.a * below * edge * canopyAt.w;
  float3 leaf = m.rgb / max(m.a, 1e-3);
  float sunUp = saturate(sunDir.y) * (1.0 - 0.8 * weather.x);
  light = leaf * (sunColor * sunUp * 0.45 + skyColor * 0.7);
  return cover;
}

// How much of the woodland floor lies here (0..1): under the canopy, in
// drifts that reach out past its edge in places and stop short in others,
// thinning on rock and steep ground, close by only (the canopy map's ~100 m).
float floorCover(float3 p, float rock, float steep) {
  // (The canopy map read here straight, with no early returns: fxc 5.0
  // overflowed its stack on a call to canopyShade from here.)
  const float2 uv = (p.xz - canopyAt.xy) * canopyAt.z;
  const float edge = saturate(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * 8.0);
  const float m = canopyMap.SampleLevel(linearWrap, uv, 0).a;
  const float top = canopyTop.SampleLevel(linearWrap, uv, 0);
  const float cover = m * saturate((top - p.y - 0.5) / 5.0) * edge;
  const float drift = noise2(p.xz * 0.45 + 3.7) * 0.6 + noise2(p.xz * 1.6 + 8.2) * 0.4 - 0.5;
  // Not one even carpet (Andy 2026-12-18: "too uniform"): it follows how
  // thick the crowns are overhead rather than filling all under them; the
  // land shows through in openings a few metres to tens of metres across
  // (moss, grass, where a gap lets the light in or the leaves blow off);
  // and how deep it lies wanders, so the second layer comes and goes.
  const float open = smoothstep(0.52, 0.7, noise2(p.xz * 0.055 + 21.0) * 0.65 + noise2(p.xz * 0.21 + 5.0) * 0.35);
  const float depth = lerp(0.5, 1.0, noise2(p.xz * 0.09 + 40.0));
  const float k = 2.0 * floorLook.z * depth * (1.0 - 0.85 * open) * saturate(smoothstep(0.1, 0.8, cover + drift * 0.5)) * (1.0 - rock) * (1.0 - steep);
  return canopyAt.w > 0.0 ? k : 0.0;
}

// A trail's wear (core/trail_wear.h, the same sums: keep the two the
// same). Its ribbon's vertices carry the land exactly as it is drawn, and
// how far right of the centre line they are in u (kTrailU + metres); the
// bare earth, the scuffed soil in drifts and islands beside it, and the
// tyres' grooves are drawn here per pixel over that, so no vertex and no
// edge of the ribbon shows as a line (Andy, 2026-12-16: "sharp edges").
static const float kTrailU = 20.0;
// (trailShape: width, swell, braid; trail_wear.h widthAt, braidAt, braidSep.)
float trailWidthAt(float2 p) {
  const float n = noise2(p * 0.03 + float2(17.3, 4.1));
  return trailShape.x * (1.0 + trailShape.y * (3.0 * n * n * n - 0.3));
}
float trailBraidAt(float2 p, float side) {
  const float n = noise2(p * 0.045 + (side > 0.0 ? float2(31.7, 8.3) : float2(7.9, 44.1)));
  return trailShape.z > 0.0 ? smoothstep(0.8 - 0.35 * trailShape.z, 0.9 - 0.35 * trailShape.z, n) : 0.0;
}
float trailBare(float off, float2 p, float wet, float dist) {
  const float n1 = noise2(p * 0.37 + float2(3.1, 7.7));
  const float n2 = noise2(p * 1.3 + float2(11.3, 2.9));
  const float n3 = noise2(p * 4.1 + float2(5.5, 1.7));
  const float n4 = noise2(p * 13.0 + float2(9.1, 4.4));
  const float mid = 0.1 * (n1 - 0.5) + 0.03 * (n2 - 0.5);
  const float a = abs(off - mid);
  const float wide = trailWidthAt(p);
  const float core = (0.1 + 0.06 * n2) * wide + 0.3 * wet;
  const float reach = (0.06 + 0.36 * n1 * n1) * sqrt(wide) + 0.4 * wet;
  const float t = (a - core) / reach;
  float patch = 0.55 * n3 + 0.3 * n4 + 0.15 * n2;
  patch = lerp(patch, 0.5, smoothstep(30.0, 120.0, dist));
  const float scrape = smoothstep(0.74, 0.84, n3 * 0.7 + n2 * 0.3) * (1.0 - smoothstep(0.42, 0.6, a)) * 0.8;
  float bare = max(smoothstep(-0.13, 0.13, patch - t), scrape * (1.0 - smoothstep(30.0, 90.0, dist)));
  [branch] if (trailShape.z > 0.0) {
    const float side = off > mid ? 1.0 : -1.0;
    const float m = trailBraidAt(p, side);
    if (m > 0.0) {
      const float sep = 0.32 + 0.4 * noise2(p * 0.11 + float2(2.3, 9.6));
      const float c2 = mid + side * (core + sep);
      const float t2 = (abs(off - c2) - 0.08 * (0.6 + 0.8 * n2)) / (0.05 + 0.15 * n1 * n1);
      bare = max(bare, m * smoothstep(-0.13, 0.13, patch - t2));
    }
  }
  return bare;
}
// Leaves over the line (trail_wear.h trailLeafCover).
float trailLeafCover(float off, float2 p, float leaves) {
  if (leaves <= 0.0) return 0.0;
  const float drift = 0.6 * noise2(p * 1.7 + float2(13.1, 6.2)) + 0.4 * noise2(p * 5.3 + float2(2.2, 19.4));
  const float edge = smoothstep(0.08, 0.4, abs(off));
  return leaves * smoothstep(0.62 - 0.35 * leaves, 0.8 - 0.35 * leaves, drift + 0.25 * edge);
}
// Stones in the line (trail_wear.h trailStone): how much of one (0..1),
// its top's tilt (xy: world x, z) and its shade (z).
float trailStone(float2 p, float amount, out float3 tiltShade) {
  tiltShade = float3(0.0, 0.0, 0.5);
  float best = 0.0;
  [unroll] for (int scale = 0; scale < 2; scale++) {
    const float cellM = scale ? 0.07 : 0.2;
    const float2 q = p / cellM;
    const float2 c = floor(q);
    [unroll] for (int j = -1; j <= 1; j++)
      [unroll] for (int i = -1; i <= 1; i++) {
        const float2 g = c + float2(i, j);
        const float h = hash21(g + float2(0.5 + 37.0 * scale, 0.5));
        if (h > amount * (scale ? 0.5 : 0.55)) continue;
        const float2 at = g + 0.2 + 0.6 * float2(hash21(g + float2(3.7, 1.9)), hash21(g + float2(8.1, 5.3)));
        const float r = 0.22 + 0.24 * hash21(g + float2(4.4, 7.7));
        const float2 d2 = (q - at) / float2(r, r * (0.7 + 0.5 * hash21(g + float2(9.9, 2.1))));
        const float d = length(d2);
        const float st = (1.0 - smoothstep(0.7, 1.0, d)) * (scale ? 0.7 : 1.0);
        if (st > best) {
          best = st;
          tiltShade = float3(d2 * (scale ? 0.25 : 0.6), hash21(g + float2(1.3, 6.6)));
        }
      }
  }
  return best;
}
float trailGroove(float off, float2 p, float wet) {
  float g = 0.0;
  [unroll] for (int r = 0; r < 2; r++) {
    const float o = (r ? 0.05 : -0.04) + 0.08 * (noise2(p * 0.21 + float2(20.5 + r, 3.0)) - 0.5) + 0.1 * (noise2(p * 0.37 + float2(3.1, 7.7)) - 0.5);
    const float d = saturate((noise2(p * 0.16 + float2(24.5 + 3.0 * r, 1.0)) - 0.5) * 3.2 + (r ? -0.1 : 0.15));
    const float q = (off - o) / 0.028;
    g = max(g, exp(-q * q) * d);
  }
  return g * saturate(1.0 - wet * 3.0);
}

// The colour light takes going through a leaf, times the leaf's own: the
// yellow-green of a leaf held up to the sun (as the sward's, grass_ps).
static const float3 leafTint = float3(1.15, 1.25, 0.55);

// Two targets: the light, and for the ambient occlusion (ao_cs,
// resolve_cs) the part of it from the sky and the ground's bounce and the
// distance from the camera.
// A third: how far the point moved on screen since last frame (resolve_cs).
struct POut {
  float4 col : SV_Target0;
  float4 aux : SV_Target1;
  float2 vel : SV_Target2;
};

float2 screenUv(float3 clipXyw) { return clipXyw.xy / clipXyw.z * float2(0.5, -0.5) + 0.5; }

// The land under and beyond the sward (core/grass.h gGrassNew): grass as
// it reads where no blade is drawn. Close to, between the leaves, it is
// the shaded thatch at their feet: darker and deeper, so a gap is depth,
// not a bright photo of a lawn. Further off, where the leaves have thinned
// away, a field seen at a glancing angle shows its tips and seed heads,
// not its feet: paler and tawnier than the same grass looked down on (a
// slope facing you is greener than the flat beyond it), and the wind's
// gusts run over it as waves of lighter colour (grass.hlsli grassGust:
// the same waves that bend the leaves close by).
// grassLook: x on, y the leaves' reach (m), z how dark under them, w how
// strong the sheen; grassTip: the tips' colour, times the photo's.
#include "grass.hlsli"
void grassGround(inout Surface s, float4 wa, float3 wb, float3 world, float3 geomN, float3 toCam, float dist) {
  const float g = smoothstep(0.25, 0.7, wa.w) * (1.0 - saturate(wb.x * 3.0));
  const float reach = grassLook.y;
  const float under = g * grassLook.z * (1.0 - smoothstep(0.45 * reach, 0.95 * reach, dist));
  s.albedo *= lerp(float3(1, 1, 1), float3(0.5, 0.58, 0.48), under);
  // The biome's grass tone (core/grass.h grassToneOf), as the blades have it.
  const float3 tipBase = float3(1.22, 1.13, 0.84);
  // (Greyed towards its own brightness first, by grassTip.w: grassSatOf.)
  s.albedo = lerp(s.albedo, dot(s.albedo, float3(0.2126, 0.7152, 0.0722)).xxx, grassTip.w * g);
  s.albedo *= lerp(float3(1, 1, 1), grassTip.rgb / tipBase, g);
  s.ao *= 1.0 - 0.3 * under;
  const float far = 1.0 - smoothstep(350.0, 800.0, dist);
  const float beyond = smoothstep(0.3 * reach, 0.9 * reach, dist) * far * g;
  [branch] if (beyond > 0.0) {
    const float graze = 1.0 - saturate(dot(geomN, toCam) / max(dist, 1e-3));
    const float gust = grassGust(world.xz, time, windShelter(world.xz));
    const float k = beyond * grassLook.w * graze * graze;
    s.albedo = lerp(s.albedo, s.albedo * tipBase * (oneWind() ? 0.86 + 0.38 * gust : 0.92 + 0.26 * gust), k);
    s.albedo *= 1.0 + beyond * (oneWind() ? 0.26 : 0.1) * (gust - 0.5);
    // And it is never one even colour: tufts and hollows a stride or two
    // across, each shading its own lee, read from far off as a mottle of
    // lighter and darker that stretches away with the view.
    const float mottle = noise2(world.xz * 1.9 + 3.0) * 0.55 + noise2(world.xz * 0.6 + 9.0) * 0.45;
    s.albedo *= 1.0 + beyond * (1.0 - smoothstep(120.0, 300.0, dist)) * 0.5 * (mottle - 0.5);
    // Nearer than that each tuft still tells: a dark foot and a lit crown
    // a hand or two across, which the view's slant draws out into the
    // short dashes a field of grass shows; gone before they would be
    // smaller than a pixel and only shimmer.
    const float tuft = noise2(world.xz * 5.3 + 1.7) * 0.6 + noise2(world.xz * 11.0 + 4.1) * 0.4;
    const float tk = beyond * (1.0 - smoothstep(55.0, 130.0, dist));
    s.albedo *= 1.0 + tk * 0.55 * (smoothstep(0.25, 0.75, tuft) - 0.55);
    s.ao *= 1.0 - tk * 0.25 * (1.0 - smoothstep(0.2, 0.55, tuft));
    // And its colour wanders, greener here and gone to straw there, in
    // drifts tens of metres across (as the leaves' own do close by).
    const float drift = noise2(world.xz * 0.045 + 21.0);
    s.albedo *= lerp(float3(1.07, 0.99, 0.86), float3(0.93, 1.03, 0.98), drift) * beyond + (1.0 - beyond);
  }
}

#if !defined(WATER_PASS) && !defined(PARTICLE_PASS) && !defined(GRASS_PASS)
POut lit(VOut i, Grads g, POut o, Surface surf, float3 albedo, float3 n, float3 geomN, float trans, float nap, float metal,
         float shine, float mirrorK, bool plant, bool impostor, bool photo, float3 toCam, float dist);  // (after main)
#endif
#if !defined(WATER_PASS) && !defined(PARTICLE_PASS) && !defined(GRASS_PASS) && !defined(PLANT_PASS) && !defined(MOSS_PASS)  // (water_ps, particle_ps, grass_ps, plant_ps and moss_ps shaders have their own main, and the helpers above)
POut main(VOut i) {
  POut o;
  shaftAt = shadowDither(i.pos.xy);
  Grads g;
  // (Across a pixel of the output, not of a smaller 3D picture: upscale.)
  g.dx = ddx(i.world) * upscale.x;
  g.dy = ddy(i.world) * upscale.x;
  // (The shorter ones, for meshes that are all of a kind (renderer.cpp
  // MeshLook), leave out what theirs never has: thing_ps the plants and all
  // that lies on the land, land_ps the plants, world_imp_ps all of it.)
#if defined(THING_PASS) || defined(IMPOSTOR_PASS)
  const bool ground = false;
#else
  const bool ground = true;
#endif
#if defined(THING_PASS) || defined(LAND_PASS)
  const bool plantsHere = false;
#else
  const bool plantsHere = true;
#endif
  // A plant's cut-out first: nothing else to do where there's no leaf.
  const float2 duvx = ddx(i.uv) * upscale.x, duvy = ddy(i.uv) * upscale.x;
  // A level of detail cross-fading with the next (world.hlsli lodCut).
  if (lodCut(i.world, i.pos.xy, i.lodAt)) discard;
  // (world_imp_ps.hlsl, its own pipeline: so the rest of the world's
  // shader carries none of the impostors' code.)
#ifdef IMPOSTOR_PASS
  const bool impostor = true;
#else
  const bool impostor = false;
#endif
  const bool plant = plantsHere && i.mat >= kPlantMaterial && !impostor && plants > 0.5 && ghost <= 0.0;
  float4 pa = 1.0;
  [branch] if (plant) {
    pa = plantAlbedo.SampleGrad(aniso, float3(i.uv, plantSlot(i.mat - kPlantMaterial)), duvx, duvy);
    if (pa.a < 0.5) discard;
  }
  // A far-off tree's impostor: its cut-out (and colour, kept in pa, so no
  // more is held through the rest of the shader than for a plant).
  [branch] if (impostor) {
    pa = impAlbedo.SampleGrad(aniso, impostorTexel(i), duvx * kImpScale, duvy * kImpScale);
    if (pa.a < 0.5) discard;
  }
  float3 toCam = camPos - i.world;
  const float dist = length(toCam);
  o.aux = float4(0, 0, 0, dist);
  // (Where it is now, without the jitter, from the pixel itself: the
  // jitter moved it by jitter * (0.5, -0.5) of the screen.)
  o.vel = (i.pos.xy * invRes - jitter * float2(0.5, -0.5)) - screenUv(i.prevClip);
  float3 n;
  // (A rounded stone brings its own normals too: a photo material, the
  // land's, with a normal; core/meshes.cpp "smooth:". Others carry none.)
  const bool ownNormal = i.mat > 0 && i.mat < kPlantMaterial && dot(i.nrm, i.nrm) > 0.25;
  if (smoothShade > 0.5 || ownNormal) {
    n = normalize(i.nrm);
  } else {
    n = normalize(cross(g.dx, g.dy));
    if (dot(n, toCam) < 0.0) n = -n;
  }

  float3 albedo = toLinear(i.col.rgb);
  float3 geomN = n;
  bool photo = !impostor && materials > 0.5 && i.mat > 0 && i.mat < kPlantMaterial && water < 0.5 && ghost <= 0.0;
  Surface surf;
  surf.albedo = albedo, surf.n = n, surf.rough = 0.9, surf.ao = 1.0;
  float trans = 0.0;
  float shine = 0.0;  // how much the wet surface mirrors the sky (the weather's puddles)
  float nap = 0.0, metal = 0.0;  // the rider and the bike: how much it is cloth, bare metal (riderLayers)
  float mirrorK = 0.0;  // how much of it is standing water, a mirror (reflect_ps, with mirrors.x)
  // A trail's ribbon (scenery.cpp trailSurface; core/trail_wear.h): the
  // land's own look at its vertices, worn here, per pixel, to bare earth
  // under the tyres and scuffed soil beside it: the earth's photo (the
  // soil's slot) by how bare, the colour drawn towards the biome's bare
  // earth (further over green ground: its colour is the plants', not the
  // soil's), and in the mud towards wet mud.
  const bool onTrail = ground && i.uv.x > kTrailU - 8.0;
  float groove = 0.0, crease = 0.0;
  float trailBareHere = 0.0;  // the trail's bare earth here (0..1; set below)
  float floorK = 0.0;  // how much of the woodland floor covers the land here (floorCover)
  [branch] if (onTrail) {
    const float off = i.uv.x - kTrailU;
    const float wet = i.uv.y > 0.5 ? saturate(i.uv.y - 1.0) : 0.0;
    float bare = trailBare(off, i.world.xz, wet, dist);
    // (Leaves lying over it: that much back to the land's own look, the
    // litter round it; not in the mud, which they sink into.)
    bare *= 1.0 - trailLeafCover(off, i.world.xz, trailSurf.y) * (1.0 - smoothstep(0.1, 0.4, wet));
    trailBareHere = bare;
    const uint slot = uint(trailLook.w);
    i.matA *= 1.0 - bare;
    i.matB *= 1.0 - bare;
    i.matA += bare * float4(slot == 0, slot == 1, slot == 2, slot == 3);
    i.matB += bare * float3(slot == 4, slot == 5, slot == 6);
    const float3 c = i.col.rgb;
    const float green = saturate((c.g - 0.5 * (c.r + c.b)) * (255.0 / 45.0));
    const float3 earth = toLinear(trailLook.rgb);
    albedo = lerp(albedo, earth, bare * lerp(0.45, 0.85, green)) * (1.0 - 0.06 * bare);
    // (Wet: darker, richer mud, trodden out over the scuffs.)
    const float3 mud = lerp(earth * 0.55, float3(0.042, 0.02, 0.008), 0.45);
    albedo = lerp(albedo, mud, bare * smoothstep(0.0, 0.35, wet) * 0.8);
    groove = trailGroove(off, i.world.xz, wet) * bare * (1.0 - smoothstep(25.0, 60.0, dist));
    // Its packed middle: trodden hard, paler and greyer (trailSurf.z, towards trailWorn).
    const float packed = trailSurf.z * bare * (1.0 - smoothstep(0.0, 0.35, wet)) *
                         saturate(1.2 - abs(off) / max(0.12, 0.14 * trailWidthAt(i.world.xz)));
    albedo = lerp(albedo, toLinear(trailWorn.rgb), packed * 0.55);
    // Stones the tyres have worn the soil off: cobbles and grit in the
    // bare earth, each its own shade, round-shouldered (their tops tilt the
    // light; shadowed where they meet the soil). Close by only: past 35 m
    // they're the photo's own speckle.
    [branch] if (trailSurf.x > 0.0 && bare > 0.05 && dist < 35.0) {
      float3 ts;
      const float stone = trailStone(i.world.xz, trailSurf.x * (1.0 - 0.7 * smoothstep(0.1, 0.5, wet)), ts) * bare *
                          (1.0 - smoothstep(20.0, 35.0, dist));
      const float3 grey = toLinear(lerp(trailWorn.rgb, float3(0.62, 0.61, 0.58), 0.45)) * lerp(0.7, 1.25, ts.z);
      albedo = lerp(albedo, grey, stone * 0.85);
      n = normalize(n + float3(ts.x, 0.0, ts.y) * stone);
      surf.n = n;
      crease = 0.45 * saturate(stone * 4.0) * (1.0 - stone);  // (the crease round each)
      groove *= 1.0 - stone;
    }
    surf.albedo = albedo;
  }
  if (photo) {
    // The woodland floor under the trees (floorCover): litter over the
    // land, as material()'s patches, the trail's bare earth left clear.
    // (Over the trail's ribbon too, which carries the land beside the
    // line: the floor stops at its bare earth, by the wear's own ragged
    // edge. Leaving the whole ribbon out drew a band with straight edges
    // down the trail: Xbox, volcano woods.)
    float4 floorIn = 0.0;
    [branch] if (ground && floorLook.w > 0.5 && i.uv.x > 1.5 && dist < 150.0) {
      const float steep = smoothstep(0.75, 0.55, geomN.y);
      // (Up to the trail's bare earth, by its own ragged edge: not by the
      // Dirt weight, which the ribbon carries across its whole width and
      // which left a dark band of bare land beside the trail.)
      floorIn.x = floorCover(i.world, saturate(i.matA.x * 1.5), steep) * (1.0 - smoothstep(110.0, 150.0, dist)) *
                  (1.0 - smoothstep(0.02, 0.3, trailBareHere));
      // Which of its two layers this pixel shows: in drifts, mixed by a
      // dither each frame (the antialiasing blends it) so no line shows.
      const float second = smoothstep(0.3, 0.7, noise2(i.world.xz * floorTile.w + 17.0) * 0.7 + noise2(i.world.xz * floorTile.w * 3.1 + 4.0) * 0.3);
      const float2 px = i.pos.xy + 5.588238 * lightLook.w;
      const float d = frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))));
      floorIn.y = frac(d * 7.13 + 0.37) < second ? 1.0 : 0.0;
      floorIn.w = d < smoothstep(0.02, 0.5, floorIn.x) ? 1.0 : 0.0;
      floorIn.z = saturate(noise2(i.world.xz * 0.19 + 13.0) * 0.7 + noise2(i.world.xz * 0.8 + 2.0) * 0.3);
      floorIn.z = smoothstep(0.2, 0.8, floorIn.z);
      floorK = saturate(floorIn.x);
    }
    surf = blendedMaterial(i.matA, i.matB, i.world, g, n, albedo, dist, floorIn);
    // The far land's cover (farcover.hlsli): its woods' crowns, fields and
    // patches. Land only (2 + metres above the water in u; not the
    // trail's ribbon); fields and lone trees only out in the skirt (v 0.05
    // + 0.4 x how wooded), the block having its own walls and trees.
    [branch] if (ground && farLook.w > 0.5 && dist > 100.0 && i.uv.x > 1.5 && !onTrail) {
      const bool skirt = i.uv.y > 0.02;
      const float woods = skirt ? saturate((i.uv.y - 0.05) / 0.4) : 0.0;
      const float4 look = float4(skirt ? farLook.x : 0.0, farLook.y, skirt ? farLook.z : 0.0, farLook.w);
      const float foot = max(length(g.dx), length(g.dy));
      const float3 covered = farCover(i.world, n, surf.albedo, woods, foot, sunDir, look, farColA.rgb, farColB.rgb, farColA.w);
      surf.albedo = lerp(surf.albedo, covered, smoothstep(100.0, 350.0, dist));
    }
    // (The tyres' grooves pressed into the bare line: darker in their bottoms.)
    surf.albedo *= 1.0 - 0.22 * groove;
    surf.ao *= (1.0 - 0.3 * groove) * (1.0 - crease);
    // Sandstone strata: on steep rock in the red-rock country, the layers
    // the sand was laid down in, level across every cliff (by height, with
    // only a slight warp): beds of different thickness and shade, a thin
    // dark bedding plane between them, and broad formations of paler and
    // deeper rock over them, as on the Colorado Plateau's walls.
    // (How steep: by the triangle's own facing too, which on the big
    // triangles far off can be a cliff where the smoothed normal isn't.)
    const float upY = min(abs(geomN.y), abs(normalize(cross(g.dx, g.dy)).y));
    [branch] if (varnish > 0.0 && i.matA.x > 0.3 && upY < 0.8) {
      float y = i.world.y + (noise2(i.world.xz * 0.004) - 0.5) * 6.0;
      float t = y / 1.7;
      float id = floor(t + 0.35 * noise2(float2(floor(t), 3.1)));  // uneven bed thickness
      float f = frac(t);
      float bed = hash21(float2(id, 11.7));
      float3 shadeBed = lerp(float3(0.86, 0.74, 0.66), float3(1.12, 1.07, 0.98), bed);
      float plane = 1.0 - 0.35 * (1.0 - smoothstep(0.0, 0.07, f)) * (0.5 + 0.5 * hash21(float2(id, 5.3)));
      float formation = noise2(float2(y / 23.0, 1.7));  // tens of metres: pale and deep formations
      float3 shadeForm = lerp(float3(0.92, 0.80, 0.74), float3(1.18, 1.10, 1.0), smoothstep(0.3, 0.75, formation));
      float k = i.matA.x * smoothstep(0.8, 0.55, upY) * varnish;
      surf.albedo *= lerp(float3(1, 1, 1), shadeBed * shadeForm * plane, k);
    }
    // Desert varnish: on steep rock, dark streaks running down from the
    // rims where water ran, in bands of different lengths across the face.
    [branch] if (varnish > 0.0 && i.matA.x > 0.3 && upY < 0.6) {
      float2 across = normalize(float2(-geomN.z, geomN.x) + 1e-4);
      float u = dot(i.world.xz, across);
      float streak = noise2(float2(u * 0.55, i.world.y * 0.025)) * 0.65 + noise2(float2(u * 2.1, i.world.y * 0.06)) * 0.35;
      float reach = noise2(float2(u * 0.12, 7.3));  // how far down this stretch of rim it runs
      float k = smoothstep(0.45, 0.75, streak) * smoothstep(0.6, 0.3, upY) * lerp(0.5, 1.0, reach) * i.matA.x * varnish;
      surf.albedo = lerp(surf.albedo, surf.albedo * float3(0.32, 0.26, 0.24), k * 0.75);
    }
    // The land's own grass, under the leaves and past them (not a stone's). The trail's
    // strip (v of 1 and up) takes it too wherever it carries grass, so its edges match
    // the land beside them; its bare earth is left alone by the Dirt weight inside.
    [branch] if (ground && grassLook.x > 0.5 && (i.uv.x > 1.5 || i.uv.y > 0.5) &&  i.matA.w * (1.0 - floorK) > 0.25) {
      // (Fading out under the woodland floor by the same weight, so it
      // doesn't stop at a line where the floor's cover passes 0.75.)
      grassGround(surf, float4(i.matA.xyz, i.matA.w * (1.0 - floorK)), i.matB, i.world, geomN, toCam, dist);
    }
    // A stone set on the land (not the land itself, nor its cliffs): its moss and lichen.
    // (Land carries 2 + its height over the water in u; a scanned boulder its occlusion, 0..1.)
    [branch] if (rocks.w > 0.5 && i.matA.x > 0.5 && i.uv.x < 1.5 && (rocks.x + rocks.y > 0.0 || i.uv.y < -0.5)) {
      boulderSkin(surf, i, g, geomN, dist);
    }
    // The wet band along the waterline: the land a hand's breadth or so
    // above a lake, a river or the sea (terrain.cpp: the texture
    // coordinates carry 2 + how high above it, 0 for what isn't land) is
    // darker and glossy with water, fading to merely damp further up, along
    // a line that wanders a little as real lapping water leaves it.
    [branch] if (ground && i.uv.x > 1.5) {  // (not a scanned boulder's occlusion, 0..1: boulderSkin)
      float above = i.uv.x - 2.0;
      float wander = noise2(i.world.xz * 0.35) * 0.6 + noise2(i.world.xz * 1.7) * 0.4;
      float wet = 1.0 - smoothstep(0.04, 0.22 + 0.3 * wander, above);
      float damp = 1.0 - smoothstep(0.2, 0.9 + 0.5 * wander, above);
      float fade = 1.0 - smoothstep(150.0, 400.0, dist);
      // (Grass holds the water less than earth, sand or stone.)
      float soak = (1.0 - 0.5 * saturate(i.matA.w)) * fade;
      // (Under the water it eases off before u reaches 1.5, where this
      // stops: it used to stop dead there, a straight-edged dark strip
      // along the shallows of a stream or river deeper than 20 cm.)
      soak *= smoothstep(-0.45, -0.05, above);
      float3 darker = surf.albedo * lerp(float3(0.82, 0.84, 0.88), float3(0.5, 0.52, 0.56), wet);
      surf.albedo = lerp(surf.albedo, darker, max(wet, damp * 0.6) * soak);
      surf.rough = lerp(surf.rough, 0.18, wet * soak * 0.85);
      // Water filling the hollows of the surface flattens its bumps.
      surf.n = normalize(lerp(surf.n, geomN, wet * soak * 0.6));
      if (mirrors.z > 0.5) shine = max(shine, wet * soak * 0.8);
    }
    // Mud on a trail (core/mud.h; trailSurface gives its vertices texture
    // coordinates 0 and 1 + how wet it is): soaked mud is dark, near half
    // as bright, and glossy, the water filling its fine detail so the sky
    // and the sun catch on it; the wettest first in its hollows (the
    // photo's height), so a churned surface glistens in patches, not as a
    // sheet. Drier, on the ridges' tops, paler and matte.
    [branch] if (ground && i.uv.y > 0.5 && (i.uv.x < 0.5 || onTrail)) {
      // (Wetter still in the weather's rain and the morning after. But
      // only where the mud is: at the trail's edges it's as dry as the
      // ground beside it (0 there), or the gloss and the darkening
      // stopped in a hard line where the trail meets the land.)
      const float m = saturate(i.uv.y - 1.0);
      const float mw = saturate(m * (1.0 + 0.6 * weather.y) + 0.3 * weather.y * smoothstep(0.0, 0.3, m));
      const float fade = 1.0 - smoothstep(90.0, 250.0, dist);
      const float speck = noise2(i.world.xz * 3.1) * 0.6 + noise2(i.world.xz * 9.0 + 3.0) * 0.4;
      const float wetK = saturate(mw * 1.35 - surf.height * 0.55 + (speck - 0.5) * 0.35) * fade * smoothstep(0.0, 0.2, mw);
      // (Wet earth is darker and richer, not greyer: water deepens its
      // colour. On the Xbox a plain darkening read grey-mauve.)
      surf.albedo = lerp(surf.albedo, pow(max(surf.albedo, 1e-4), 1.3) * float3(1.12, 0.98, 0.8), wetK);
      surf.albedo *= lerp(1.0, 0.6, wetK);
      // (A sheen, not a mirror: at a glancing angle further off a glossy
      // surface turns to the sky's colour and the mud read as a silver
      // ribbon through the trees on the Xbox, 0.1.454.22. So the gloss
      // eases off with distance.)
      const float nearK = 1.0 - smoothstep(8.0, 30.0, dist);
      surf.rough = lerp(surf.rough, lerp(0.45, 0.22, nearK), wetK);
      surf.n = normalize(lerp(surf.n, geomN, wetK * 0.5));
      const float crust = saturate(0.35 - wetK) * step(0.02, mw) * fade;
      surf.albedo *= 1.0 + 0.25 * crust;
      // (The sky mirrored in it only in the weather's wet: the reflection
      // below takes no account of the canopy over a path.)
      // (With mirrors.z it does, and mud shines whatever the weather.)
      shine = max(shine, wetK * (mirrors.z > 0.5 ? 0.7 : 0.4 * weather.y));
    }
    // The weather's wet ground (core/weather.h): dew, rain, the morning
    // after it. Soaked earth, dirt and sand darken most (to about half),
    // grass and rock less, and all of it turns glossier; tarmac darkens a
    // little and shines. Standing water collects on level dirt, earth and
    // tarmac, in the hollows of the surface first (its height map) and in
    // patches, mirror-smooth and dark, and while it rains, ringed by drops.
    [branch] if (weather.y > 0.0) {
      const float wetK = weather.y * (1.0 - saturate(i.matB.z));  // (not snow)
      const float porous = dot(i.matA, float4(0.35, 0.55, 0.55, 0.45)) + dot(i.matB.xy, float2(0.55, 0.3));
      surf.albedo *= 1.0 - porous * wetK * 0.85;
      // (Glossier all over, not only on the smooth stuff: wet grass and
      // earth catch the sky at a glancing angle, which is most of what
      // reads as wet from the saddle. 0.1.454.12 looked dry.)
      surf.rough = lerp(surf.rough, min(surf.rough * 0.45, 0.4 - 0.2 * saturate(i.matB.y + i.matA.x)), wetK);
      shine = max(shine, wetK * 0.6);  // (mud's own, above, may be more)
      const float level0 = smoothstep(0.95, 0.99, geomN.y);
      const float holds = saturate(i.matB.x + i.matA.z * 0.8 + i.matB.y * 0.7);
      [branch] if (level0 * holds > 0.0 && dist < 250.0) {
        float patchy = noise2(i.world.xz * 0.3) * 0.6 + noise2(i.world.xz * 1.1 + 7.0) * 0.4;
        float level = patchy * 0.75 + (1.0 - surf.height) * 0.4 + (weather.y - 1.0) * 0.35;
        float pool = smoothstep(0.64, 0.7, level) * level0 * holds * (1.0 - smoothstep(150.0, 250.0, dist));
        float3 pn = geomN;
        [branch] if (weather.z > 0.0 && pool > 0.0 && dist < 60.0) {
          float2 tilt = rainRings(i.world.xz, time) * weather.z * (1.0 - smoothstep(25.0, 60.0, dist));
          pn = normalize(pn + float3(tilt.x, 0.0, tilt.y) * 0.5);
        }
        surf.albedo *= lerp(1.0, 0.35, pool);
        surf.rough = lerp(surf.rough, 0.03, pool);
        surf.n = normalize(lerp(surf.n, pn, pool));
        shine = lerp(shine, 1.0, pool);
        mirrorK = pool;
      }
    }
    albedo = surf.albedo;
    n = surf.n;
  } else if (plant) {
    surf = plantMaterial(i, pa, g, albedo, duvx, duvy, toCam, dist, trans);
    // Wet leaves and bark: a little darker, and glossy.
    surf.albedo *= 1.0 - 0.15 * weather.y;
    surf.rough *= 1.0 - 0.35 * weather.y;
    albedo = surf.albedo;
    // The rider and the bike (tools/rider): the green of their atlases'
    // surface map is not a leaf's translucency but what the thing is made
    // of (world.hlsli riderLayers; atlas.py LOOK). Under a half, cloth: its
    // nap catches the light at a glancing angle. Over it, gloss (lacquer
    // over paint, a lens: smoother than the map can say, and it mirrors
    // the sky), and from three quarters bare metal, which has no colour of
    // its own in the shade, only what it mirrors, tinted.
    [branch] if (any(riderLayers == float(i.mat - kPlantMaterial))) {
      const float look = (trans * 2.0 - 1.0) * riderLook.x;
      trans = 0.0;
      nap = saturate(-look * 1.1 - 0.06);
      const float gloss = saturate(look * 2.2 - 0.08);
      metal = saturate(look * 2.0 - 1.0);
      surf.rough *= 1.0 - 0.45 * gloss;
      shine = gloss * riderLook.z;
      albedo *= 1.0 - 0.85 * metal;
      // Mud and dust on them (core/rider_dirt.h; world.hlsli riderMud): each
      // vertex says how much lands there (matB.z, Rider::splash), and it
      // lies where that, times how much the ride has put on him, comes over
      // a spatter, in the part's own metres (matA, world_vs) so it stays put
      // on him: flecks 3 to 15 mm across and three times as long along the
      // spray (up the back and a little forward), bigger splats among them,
      // and both denser in clumps a few centimetres across; round them a
      // wash of finer dots. Their sum is stretched to near even odds 0..1,
      // so the weight says what share is covered: specks where a little
      // lands, a coat where most does. Where a pixel covers a fleck it gives
      // way to its mean, its edges as soft as the pixel (no shimmer). Thick
      // wet mud is darker and shines, its thin drier edges paler; nothing
      // of the cloth's nap or the metal shows through it.
      // (tools/rider/preview.py MUD_OSL is this, line for line.)
      const float mw = i.matB.z * riderMud.a;
      [branch] if (mw > 0.0) {
        const float3 q = i.matA.xyz;
        const float pix = length(g.dx) + length(g.dy);  // (about two pixels, in metres)
        const float along = 0.55 * q.x + 0.835 * q.y, across = 0.835 * q.x - 0.55 * q.y;
        const float u1 = saturate(pix * 200.0 - 0.5), u2 = saturate(pix * 80.0 - 0.5);
        const float f1 = lerp(noise3(float3(across * 200.0, along * 65.0, q.z * 200.0)), 0.5, u1);
        const float f2 = lerp(noise3(float3(across * 80.0, along * 28.0, q.z * 80.0) + 7.3), 0.5, u2);
        const float clump = noise2(float2(q.z * 24.0 + across * 13.0, along * 10.0) + 4.1);
        const float dots = lerp(noise2(float2((q.z - 0.6 * across) * 300.0, along * 140.0)), 0.5, saturate(pix * 300.0 - 0.5));
        const float soft = riderMudLook.y * 0.6 + 0.25 * u1;
        const float spat = saturate((f1 * 0.55 + f2 * 0.25 + clump * 0.2 - 0.5) * 3.0 + 0.5);
        const float d = mw * 1.1 - 0.1 - spat;
        const float wash = smoothstep(0.0, soft, mw * 0.8 - 0.1 - saturate((dots - 0.5) * 3.0 + 0.5)) * 0.6;
        const float caked = max(smoothstep(0.0, soft, d), wash) * riderMudLook.z;
        const float thick = saturate(d / (soft * 3.0 + 0.1));
        albedo = lerp(albedo, riderMud.rgb * (lerp(1.5, 0.95, thick) * lerp(0.88, 1.12, clump)), caked);
        surf.rough = lerp(surf.rough, lerp(0.92, lerp(0.7, 0.35, thick), riderMudLook.x), caked);
        nap *= 1.0 - caked;
        metal *= 1.0 - caked;
        shine = lerp(shine, 0.45 * riderMudLook.x * thick, caked);
      }
    }
    geomN = normalize(i.nrm);
    n = surf.n;
    photo = true;  // lit as the photo materials are
  } else if (impostor) {
    // Baked as the near tree's own colour; the vertex colour is the tint
    // it was placed with, over 200 (core/meshes.cpp appendImpostor).
    float4 inrm = impNormal.SampleGrad(aniso, impostorTexel(i), duvx * kImpScale, duvy * kImpScale);
    surf.albedo = pa.rgb * albedo / 0.585;
    float3 m = normalize(inrm.xyz * 2.0 - 1.0);
    float c = cos(i.matA.w), sn = sin(i.matA.w);
    surf.n = float3(c * m.x + sn * m.z, m.y, -sn * m.x + c * m.z);
    surf.rough = 0.8;
    surf.ao = inrm.a;
    trans = i.matB.x;
    albedo = surf.albedo;
    n = geomN = surf.n;
    photo = true;
  }
  if (water > 0.5 && n.y > 0.9) {
    // Ripples: a normal from a few sliding waves, the sky's colour at a
    // glancing angle, and the sun's glint.
    float2 p = i.world.xz;
    float2 w = float2(sin(p.x * 0.35 + time * 1.1) + sin(p.y * 0.5 - time * 0.8) * 0.6,
                      cos(p.y * 0.3 + time * 0.9) + cos((p.x + p.y) * 0.45 + time * 1.3) * 0.5);
    n = normalize(float3(w.x * 0.06, 1.0, w.y * 0.06));
    float3 v = normalize(camPos - i.world);
    float fres = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    float3 h = normalize(v + sunDir);
    float glint = pow(max(dot(n, h), 0.0), 120.0) * 2.5;
    float3 col = lerp(albedo * (sunColor * 0.6 + skyColor), skyColor * 1.6, fres * 0.7) + sunColor * glint * shadow(i.world, float3(0, 1, 0), i.pos.xy);
    float keepW;
    col = throughAir(col, i.world, keepW);
    o.col = float4(max(col, 0.0), 1.0);
    return o;
  }
  snowHere = photo && !plant ? saturate(i.matB.z) : 0.0;
  return lit(i, g, o, surf, albedo, n, geomN, trans, nap, metal, shine, mirrorK, plant, impostor, photo, toCam, dist);
}
#endif

#if !defined(WATER_PASS) && !defined(PARTICLE_PASS) && !defined(GRASS_PASS)
// A surface's light: the sun and what shades it, the sky and the ground's
// bounce, the haze between. The one sum for all of the world but the grass
// and the water, in main and in plant_ps. o brings the motion. shine and
// after: main's, 0 for a plant but the rider.
POut lit(VOut i, Grads g, POut o, Surface surf, float3 albedo, float3 n, float3 geomN, float trans, float nap, float metal,
         float shine, float mirrorK, bool plant, bool impostor, bool photo, float3 toCam, float dist) {
  float mirrorW = 0.0;  // the share reflect_ps adds (its Fresnel and all)
  float wetMark = 0.0;  // a wet surface whose reflection reflect_ps adds: its mark for the alpha (4 and up)
  float ndl = max(dot(n, sunDir), 0.0);
  // (The shadow by the surface's own facing: a bumpy normal mustn't move its bias.
  // A leaf lit from behind takes it by the side the sun is on.)
  float3 shN = trans > 0.0 && dot(geomN, sunDir) < 0.0 ? -geomN : geomN;
  // (An impostor is a flat square through the tree's middle: it looks the
  // shadow up from half a tree towards the sun, so the square's own shadow,
  // square on to the sun, doesn't fall across it. Inside its crown the sky
  // and the sun are both hidden in part: its openness stands for both.)
  const float3 shAt = impostor ? i.world + sunDir * i.matB.y * 0.4 : i.world;
  float blocker = 0.0;
  float sh = max(dot(shN, sunDir), 0.0) > 0.0 || ndl > 0.0 ? shadowFrom(shAt, shN, i.pos.xy, blocker) : 0.0;
  float3 canopyLight;
  const float canopy = ghost > 0.0 ? 0.0 : canopyShade(i.world, canopyLight);
  // Sun flecks in the shade of the canopy (not of a trunk, a bush or the
  // rider close by): the thicker it is, the fewer.
  // (By how high what shades it stands above it: a trunk's shadow, from
  // low down, stays whole. The gap's height for the flecks' size from the
  // canopy map, which is smooth, not the shadow map's texels: from those
  // it jumped by metres as the leaves swayed, and the flecks with it.)
  [branch] if (!impostor && canopyAt.w > 0.0 && canopy > 0.05) {
    float k = saturate((blocker * sunDir.y - 4.0) / 3.0) * saturate(canopy * 4.0);
    [branch] if (k > 0.0) {
      float dens = lerp(0.55, 0.25, saturate(canopy / canopyAt.w));
      const float2 cuv = (i.world.xz - canopyAt.xy) * canopyAt.z;
      const float up = clamp((canopyTop.SampleLevel(linearWrap, cuv, 0) - i.world.y) / max(sunDir.y, 0.1), 4.0, 80.0);
      sh = max(sh, 0.9 * k * sunFlecks(i.world, up, dens, dist, max(length(g.dx), length(g.dy))));
    }
  }
  if (impostor) sh *= lerp(0.35, 1.0, surf.ao);
  // The sun reaching a leaf's far side: in the shade of leaves just in
  // front of it some still comes, let through by them (each a leaf's depth
  // or so of foliage, blocker metres of it), so a crown against the sun
  // glows from its edge inwards instead of stopping at the first leaf. Not
  // from what stands well in front (a trunk, another tree).
  float shThrough = sh;
  [branch] if (skySide.w > 0.5 && trans > 0.0 && blocker > 0.0) shThrough = max(sh, 0.55 * exp(-blocker / 0.45));
  // The clouds' shadows, drifting over the land (clouds.hlsli).
  if (night < 0.5 && cloudOff < 0.5) {
    const float cs = cloudShade(i.world);
    sh *= cs;
    shThrough *= cs;
  }
  // Contact shadows (contact_cs): where this touches the ground or something
  // else, the short shadow the maps can't draw. (Not on the far trees'
  // impostors, nor the ghost, which aren't in the depth they come from.)
  if (!impostor && ghost <= 0.0) sh *= contactLit(i.pos.xy);
  // Hemisphere ambient: sky from above, warm bounce from the ground; under
  // the trees, the canopy's light in place of the sky it hides.
  // Or as much of the sky as this place sees, and the light of what hides
  // the rest (sky_ambient.hlsli).
  const SkyAt skyHere = skyAt(i.world, geomN, canopy, canopyLight);
  const float3 skyIn = skyHere.over;
  float3 ambient = skyShade(skyHere, n);
  // The same from the leaf's other side, through it.
  [branch] if (skySide.w > 0.5 && trans > 0.0) ambient += leafTint * trans * 0.6 * skyShade(skyHere, -n);
  float lay = 1.0;
#if !defined(PLANT_PASS) && !defined(IMPOSTOR_PASS)
  [branch] if (frontRain.w > 0.0 && !plant && !impostor && ndl > 0.0) lay = roughLay(n, normalize(toCam), ndl, surf.rough, albedo);
#endif
  float3 col = albedo * (sunColor * ndl * lay * sh + ambient * surf.ao);
  // Sun through a leaf: strongest looking towards the sun, a little from any side lit from behind.
  [branch] if (trans > 0.0) {
    float back = saturate(-dot(geomN, sunDir));
    float toward = pow(saturate(dot(-normalize(toCam), sunDir)), 4.0);
    // (A leaf lets through about as much light as it gives back, yellower:
    // what it took is the blue and the red. Before, its colour squared: a
    // tenth of that for a dark green leaf, and a crown against the sun was
    // a black cut-out.)
    [branch] if (skySide.w > 0.5) {
      col += albedo * leafTint * sunColor * shThrough * trans * (0.8 * back + 1.1 * toward);
    } else {
      col += albedo * albedo * sunColor * sh * trans * (0.6 * back + 1.4 * toward);
    }
  }
  float3 ambientPart = albedo * ambient * surf.ao;
  if (photo) {
    float3 v = normalize(toCam);
    // (Metal's highlight is its own colour's, not a lacquer's 4%; held down, so a chain's links don't flare.)
    float3 glint = sunSpecular(n, v, sunDir, surf.rough);
    [flatten] if (metal > 0.0) glint = min(glint * lerp(1.0, surf.albedo * 25.0, metal), 12.0);
    col += sunColor * glint * sh;
#if !defined(PLANT_PASS) && !defined(IMPOSTOR_PASS)
    [branch] if (snowHere * frontRain.z > 0.02 && ndl * sh > 0.02) col += sunColor * snowGlints(i.world, geomN, v, dist) * snowHere * frontRain.z * 7.0 * sh;
#endif
    // Cloth: the fibres standing off it light up towards its edges, where the view runs along them.
#ifndef PLANT_PASS
    // (Moss's too, in its own colour.)
    const float fibres = nap * riderLook.y + mossNap * frontRain.w * 1.2;
    [branch] if (fibres > 0.0) {
      const float edge = pow(1.0 - saturate(dot(n, v)), 3.0);
      const float3 fuzz = fibres * edge * lerp(albedo, 1.0, mossNap > 0.0 ? 0.03 : 0.35);
      col += fuzz * (sunColor * sh * saturate(dot(n, sunDir) * 0.7 + 0.3) + ambient * surf.ao);
      ambientPart += fuzz * ambient * surf.ao;
    }
#endif
    // A little of the sky in the surface at a glancing angle.
    // (Not on a plant, whose bent normals turn away from the camera at its
    // edges: there it would ring each leaf and cactus in blue.)
    float fres = plant || impostor ? 0.04 : 0.04 + 0.96 * pow(1.0 - saturate(dot(n, v)), 5.0) * (1.0 - surf.rough);
    col += skyIn * fres * surf.ao * 0.5;
    // Wet ground mirrors the sky (the puddles most): the sky the way the
    // view bounces off it, by Fresnel and how smooth it is. Counted with
    // the shade's light, so the ambient occlusion takes it out under the
    // trees and in the corners, where the sky isn't there to be seen.
    [branch] if (shine > 0.0) {
      float3 r = reflect(-v, n);
      float f = 0.02 + 0.98 * pow(1.0 - saturate(dot(n, v)), 5.0);
      float3 mir = skyAlong(r), fr = f;
      // (The rider's and the bike's gloss: what faces down mirrors the ground, and by night the biome's own
      // sky; metal mirrors in its own colour, from straight on too. The land's puddles face up, and are as before.)
      [flatten] if (plant) {
        mir = lerp(night > 0.5 ? skyColor : mir, groundColor, saturate(-r.y * 2.5));
        fr = lerp(fr, surf.albedo + (1.0 - surf.albedo) * (f - 0.02) / 0.98, metal);
      }
      float3 env = mir * fr * shine * (1.0 - surf.rough) * (1.0 - surf.rough) * surf.ao * (skyHere.field > 0.5 ? 0.2 + 0.8 * skyHere.open : 1.0 - 0.8 * canopy);
      // Standing water mirrors more than the sky: the trees, the banks,
      // the rider. Its share is left out here and added after the scene
      // by reflect_ps, which can see them (told how much in the alpha).
      [branch] if (mirrors.x > 0.5 && mirrorK > 0.0 && ghost <= 0.0) {
        mirrorW = f * mirrorK * (1.0 - surf.rough) * (1.0 - surf.rough);
        env *= 1.0 - mirrorK;
      }
      // Nor does wet rock and mud mirror only the sky: what stands round
      // it, smeared by how rough it is (reflect_ps, near enough to see).
      // Told in the alpha: 4 + 2 x how rough (0..3) + the root of its share.
      [branch] if (mirrors.z > 0.5 && !plant && mirrorW <= 0.0 && ghost <= 0.0) {
        const float gone = 1.0 - smoothstep(25.0, 40.0, dist);
        const float share = f * shine * (1.0 - surf.rough) * (1.0 - surf.rough) * surf.ao * gone;
        [branch] if (share > 0.002) {
          wetMark = 4.0 + 2.0 * floor(saturate((surf.rough - 0.1) / 0.5) * 3.0 + 0.5) + min(sqrt(share), 0.99);
          env *= 1.0 - gone;
        }
      }
      col += env;
      ambientPart += env;
    }
  }
  // A soft rim on the side away from the sun, so silhouettes read.
  // (By the surface's own facing, and fainter on the photo materials.)
  float rim = pow(1.0 - (plant || impostor ? abs(dot(geomN, normalize(toCam))) : max(dot(geomN, normalize(toCam)), 0.0)), 3.0);
  col += albedo * skyIn * rim * (photo ? 0.1 : 0.35);

  // At night the brightest colours are lights: they shine whatever the moon does.
  if (glow > 0.0) {
    float bright = max(max(i.col.r, i.col.g), i.col.b);
    col += albedo * glow * 1.8 * smoothstep(0.86, 0.97, bright);
  }

  // The ghost: pale and see-through, with a glow round its edges.
  float alpha = 1.0;
  if (ghost > 0.0) {
    col = lerp(col, float3(0.75, 0.92, 1.1), 0.55) + float3(0.35, 0.5, 0.7) * rim;
    alpha = ghost + (1.0 - ghost) * rim * 0.6;
    ambientPart = 0;
  }

  float keep;
  col = throughAir(col, i.world, keep);

  // Linear light, out to the HDR target: the composite tone-maps it.
  // (Over 1.5: a mirror for reflect_ps, 2 + its share; from 4, wet ground. Nothing else here
  // writes over 1, and the opaque world isn't blended.)
  o.col = float4(max(col, 0.0), mirrorW > 0.0 ? 2.0 + mirrorW : wetMark > 0.0 ? wetMark : alpha);
  o.aux = float4(max(ambientPart, 0.0) * keep, dist);
  return o;
}
#endif

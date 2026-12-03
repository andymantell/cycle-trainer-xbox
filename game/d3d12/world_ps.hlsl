#include "world.hlsli"
#include "atmosphere.hlsli"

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

static const float PI = 3.14159265;

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  nointerpolation uint mat : MATERIAL;
  float4 curClip : CURCLIP;
  float4 prevClip : PREVCLIP;
};

struct Surface {
  float3 albedo;
  float3 n;
  float rough;
  float ao;
};

float3 unpackNormal(float2 xy) {
  float2 v = xy * 2.0 - 1.0;
  return float3(v, sqrt(saturate(1.0 - dot(v, v))));
}

// A material laid on from three sides (triplanar), so neither the land nor
// the rocks need texture coordinates. The vertex colour keeps the hue: the
// photo is scaled so its average comes out as that colour, and its detail
// stays. Far off, where a repeating photo would show its tiling, it fades
// to that average. Normals: "whiteout" blending onto the surface's own.
Surface material(uint layer, float3 p, float3 n, float3 tint, float dist) {
  Surface s;
  float scale = matScale[layer / 4][layer % 4];
  float3 w = pow(abs(n), 4.0);
  w /= w.x + w.y + w.z;
  // Side projections run v down the world's y, so a photo's up is up.
  float2 uvX = float2(p.z, -p.y) * scale, uvY = p.xz * scale, uvZ = float2(p.x, -p.y) * scale;
  float3 a = 0, sf = 0, nw = 0;
  if (w.x > 0.02) {
    a += w.x * albedoTex.Sample(aniso, float3(uvX, layer)).rgb;
    sf += w.x * surfaceTex.Sample(aniso, float3(uvX, layer)).rgb;
    float3 t = unpackNormal(normalTex.Sample(aniso, float3(uvX, layer)).rg);
    t.y = -t.y;  // the texture's +v is the world's -y here
    t = float3(t.xy + n.zy, abs(t.z) * n.x);
    nw += w.x * t.zyx;
  }
  if (w.y > 0.02) {
    a += w.y * albedoTex.Sample(aniso, float3(uvY, layer)).rgb;
    sf += w.y * surfaceTex.Sample(aniso, float3(uvY, layer)).rgb;
    float3 t = unpackNormal(normalTex.Sample(aniso, float3(uvY, layer)).rg);
    t = float3(t.xy + n.xz, abs(t.z) * n.y);
    nw += w.y * t.xzy;
  }
  if (w.z > 0.02) {
    a += w.z * albedoTex.Sample(aniso, float3(uvZ, layer)).rgb;
    sf += w.z * surfaceTex.Sample(aniso, float3(uvZ, layer)).rgb;
    float3 t = unpackNormal(normalTex.Sample(aniso, float3(uvZ, layer)).rg);
    t.y = -t.y;
    t = float3(t.xy + n.xy, abs(t.z) * n.z);
    nw += w.z * t.xyz;
  }
  // The smallest mip is close to the photo's average colour and surface.
  float3 mean = albedoTex.SampleLevel(aniso, float3(0.5, 0.5, layer), 16).rgb;
  float3 meanSf = surfaceTex.SampleLevel(aniso, float3(0.5, 0.5, layer), 16).rgb;
  float3 ratio = clamp(tint / max(mean, 0.01), 0.0, 4.0);
  float far = smoothstep(150.0, 700.0, dist);
  s.albedo = lerp(a * ratio, tint, far);
  s.n = normalize(lerp(normalize(nw), n, far));
  sf = lerp(sf, meanSf, far);
  s.rough = clamp(sf.r, 0.3, 1.0);
  s.ao = lerp(1.0, sf.b, 0.8);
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

// The haze's colour: the sky's own, looking the same way (just above the
// horizon for anything below it), so the land fades into the sky behind
// it. By night, the biome's horizon colour.
float3 hazeColour(float3 world) {
  if (night > 0.5) return untoned(toLinear(fogColor));
  float3 d = normalize(world - camPos);
  d = normalize(float3(d.x, max(d.y, 0.01), d.z));
  return skyLut.SampleLevel(aniso, lutUv(d, sunAz), 0).rgb * skyScale;
}

// How much haze: a little with distance from the camera, and all of it
// towards the edge of the land.
float haze(float3 world) {
  float nearH = smoothstep(fogStart, fogEnd, length(camPos - world)) * 0.85;
  float farH = smoothstep(horizon.z, horizon.w, length(world.xz - horizon.xy));
  return max(nearH, farH);
}

// How lit by the sun a point is, 0..1, from the first shadow map that
// holds it: the near one, the middle one, else the whole block's. Each is
// read 3 x 3 with the hardware's own filtering on each read (so 4 depths
// each). Near a map's edge the next map takes over, dithered by pixel, so
// there's no line where they meet.
float shadow(float3 world, float3 n, float2 pixel) {
  float slope = saturate(1.0 - dot(n, sunDir));
  float dither = frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
  [unroll] for (int c = 0; c < 3; c++) {
    float texel = cascadeTexel[c];
    if (texel <= 0.0) continue;
    // A texel's push along the normal, and the depth bias in texels.
    float3 p = world + n * texel * 1.5;
    float4 lp = mul(cascadeVP[c], float4(p, 1.0));
    float3 ndc = lp.xyz / lp.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (edge <= 0.0 || ndc.z >= 1.0) continue;
    if (c < 2 && edge < 0.06 && dither > edge / 0.06) continue;
    float z = ndc.z - cascadeBias[c] * texel * (1.0 + 3.0 * slope);
    float lit = 0.0;
    [unroll] for (int x = -1; x <= 1; x++)
      [unroll] for (int y = -1; y <= 1; y++)
        lit += shadowMap.SampleCmpLevelZero(shadowCmp, float3(uv + float2(x, y) * shadowTexel * 1.5, c), z);
    return lit / 9.0;
  }
  return 1.0;
}

// Two targets: the light, and for the ambient occlusion (ao_ps,
// ao_apply_ps) the part of it from the sky and the ground's bounce and the
// distance from the camera.
// A third: how far the point moved on screen since last frame (taa_ps).
struct POut {
  float4 col : SV_Target0;
  float4 aux : SV_Target1;
  float2 vel : SV_Target2;
};

float2 screenUv(float4 clip) { return clip.xy / clip.w * float2(0.5, -0.5) + 0.5; }

POut main(VOut i) {
  POut o;
  // Looking down on singletrack in the woods, the trees between the camera
  // and the rider would hide them: so a tube of clear air is kept along
  // that line of sight. Only the parts of plants that sway are cut.
  if (peek.w > 0.0 && i.col.a < 0.995) {
    float3 ray = peek.xyz - camPos;
    float len = length(ray);
    ray /= len;
    float along = dot(i.world - camPos, ray);
    if (along < len + 1.0) {
      float off = length(i.world - camPos - ray * along);
      // A ragged edge, two pixels coarse, rather than a hard circle.
      float dither = fmod(floor(i.pos.x * 0.5) + floor(i.pos.y * 0.5), 2.0);
      if (off < peek.w * (0.8 + 0.2 * dither)) discard;
    }
  }
  float3 toCam = camPos - i.world;
  const float dist = length(toCam);
  o.aux = float4(0, 0, 0, dist);
  o.vel = screenUv(i.curClip) - screenUv(i.prevClip);
  float3 n;
  if (smoothShade > 0.5) {
    n = normalize(i.nrm);
  } else {
    n = normalize(cross(ddx(i.world), ddy(i.world)));
    if (dot(n, toCam) < 0.0) n = -n;
  }

  float3 albedo = toLinear(i.col.rgb);
  float3 geomN = n;
  bool photo = materials > 0.5 && i.mat > 0 && water < 0.5 && ghost <= 0.0;
  Surface surf;
  surf.albedo = albedo, surf.n = n, surf.rough = 0.9, surf.ao = 1.0;
  if (photo) {
    surf = material(i.mat - 1, i.world, n, albedo, length(toCam));
    albedo = surf.albedo;
    n = surf.n;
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
    col = lerp(col, hazeColour(i.world), haze(i.world));
    o.col = float4(max(col, 0.0), 1.0);
    return o;
  }
  float ndl = max(dot(n, sunDir), 0.0);
  // (The shadow by the surface's own facing: a bumpy normal mustn't move its bias.)
  float sh = max(dot(geomN, sunDir), 0.0) > 0.0 || ndl > 0.0 ? shadow(i.world, geomN, i.pos.xy) : 0.0;
  // Hemisphere ambient: sky from above, warm bounce from the ground.
  float3 ambient = lerp(groundColor, skyColor, n.y * 0.5 + 0.5);
  float3 col = albedo * (sunColor * ndl * sh + ambient * surf.ao);
  float3 ambientPart = albedo * ambient * surf.ao;
  if (photo) {
    float3 v = normalize(toCam);
    col += sunColor * sunSpecular(n, v, sunDir, surf.rough) * sh;
    // A little of the sky in the surface at a glancing angle.
    float fres = 0.04 + 0.96 * pow(1.0 - saturate(dot(n, v)), 5.0) * (1.0 - surf.rough);
    col += skyColor * fres * surf.ao * 0.5;
  }
  // A soft rim on the side away from the sun, so silhouettes read.
  // (By the surface's own facing, and fainter on the photo materials.)
  float rim = pow(1.0 - max(dot(geomN, normalize(toCam)), 0.0), 3.0);
  col += albedo * skyColor * rim * (photo ? 0.1 : 0.35);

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

  float hz = haze(i.world);
  col = lerp(col, hazeColour(i.world), hz);

  // Linear light, out to the HDR target: the composite tone-maps it.
  o.col = float4(max(col, 0.0), alpha);
  o.aux = float4(max(ambientPart, 0.0) * (1.0 - hz), dist);
  return o;
}

#include "world.hlsli"

Texture2D<float> shadowMap : register(t0);
SamplerState pointClamp : register(s1);

struct VOut {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float4 light : LIGHTPOS;
  float3 nrm : NORMAL;
};

float3 toLinear(float3 c) { return pow(c, 2.2); }

// The haze colour before the tone curve, so that full haze comes out as
// exactly the sky's horizon colour.
float3 hazeColour() {
  float3 f = min(toLinear(fogColor), 1.5);
  return 0.75 * f / (1.6 - f);
}

// How much haze: a little with distance from the camera, and all of it
// towards the edge of the land.
float haze(float3 world) {
  float nearH = smoothstep(fogStart, fogEnd, length(camPos - world)) * 0.85;
  float farH = smoothstep(horizon.z, horizon.w, length(world.xz - horizon.xy));
  return max(nearH, farH);
}

float shadow(float4 lightPos, float3 n) {
  float3 ndc = lightPos.xyz / lightPos.w;
  float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || ndc.z >= 1.0) return 1.0;
  float slope = saturate(1.0 - dot(n, sunDir));
  // Tuned at 2048 texels; a coarser map (Low quality) needs it as much
  // bigger as its texels are, or the ground stripes with its own shadow.
  float bias = biasUnit * (0.08 + 0.5 * slope) * max(shadowTexel * 2048.0, 1.0);
  float lit = 0.0;
  [unroll] for (int x = -1; x <= 1; x++)
    [unroll] for (int y = -1; y <= 1; y++) {
      float d = shadowMap.SampleLevel(pointClamp, uv + float2(x, -y) * shadowTexel * 1.2, 0);
      lit += ndc.z - bias > d ? 0.0 : 1.0;
    }
  return lit / 9.0;
}

float4 main(VOut i) : SV_Target {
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
  float3 n;
  if (smoothShade > 0.5) {
    n = normalize(i.nrm);
  } else {
    n = normalize(cross(ddx(i.world), ddy(i.world)));
    if (dot(n, toCam) < 0.0) n = -n;
  }

  float3 albedo = toLinear(i.col.rgb);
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
    float3 col = lerp(albedo * (sunColor * 0.6 + skyColor), skyColor * 1.6, fres * 0.7) + sunColor * glint * shadow(i.light, n);
    col = lerp(col, hazeColour(), haze(i.world));
    col = col / (col + 0.75) * 1.6;
    return float4(pow(saturate(col), 1.0 / 2.2), 1.0);
  }
  float ndl = max(dot(n, sunDir), 0.0);
  float sh = ndl > 0.0 ? shadow(i.light, n) : 0.0;
  // Hemisphere ambient: sky from above, warm bounce from the ground.
  float3 ambient = lerp(groundColor, skyColor, n.y * 0.5 + 0.5);
  float3 col = albedo * (sunColor * ndl * sh + ambient);
  // A soft rim on the side away from the sun, so silhouettes read.
  float rim = pow(1.0 - max(dot(n, normalize(toCam)), 0.0), 3.0);
  col += albedo * skyColor * rim * 0.35;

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
  }

  col = lerp(col, hazeColour(), haze(i.world));

  // Filmic-ish curve, then back to sRGB.
  col = col / (col + 0.75) * 1.6;
  return float4(pow(saturate(col), 1.0 / 2.2), alpha);
}

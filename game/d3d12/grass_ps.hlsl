// The sward's own light (core/grass.h gGrassNew; grass2_vs.hlsl): a thin
// leaf, not the land. The sun on its face and through it (looking towards
// the sun a meadow glows yellow-green: half the light a leaf gets comes
// out of its far side), the feet in their neighbours' shade and closed to
// the sky, a faint gloss on the living leaves, none on the dead. The
// shadows, the canopy, the clouds and the air as the rest of the world has
// them (world_ps.hlsl's helpers), and the same three outputs.
#define GRASS_PASS 1
#include "world_ps.hlsl"
#include "grass.hlsli"

// The sun on a leaf, from the first shadow map that holds it, as
// world_ps's shadowFrom but one filtered read (the hardware's 2 x 2), not
// nine: a leaf is a few pixels wide and stirs in the wind, and the
// antialiasing softens the rest. Under a canopy the whole thing is read
// instead (the sun flecks want how high the shade is).
float leafLit(float3 world, float3 n, float2 pixel) {
  float slope = saturate(1.0 - dot(n, sunDir));
  float dither = shadowDither(pixel);
  float rider = riderLit(world, n, slope);
  [unroll] for (int c = 0; c < 3; c++) {
    float texel = cascadeTexel[c];
    if (texel <= 0.0) continue;
    float3 p = world + n * texel * 1.5;
    float4 lp = mul(cascadeVP[c], float4(p, 1.0));
    float3 ndc = lp.xyz / lp.w;
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    if (edge <= 0.0 || ndc.z >= 1.0) continue;
    if (c < 2 && edge < 0.06 && dither > edge / 0.06) continue;
    float z = ndc.z - cascadeBias[c] * texel * (1.0 + 3.0 * slope);
    return min(lerp(1.0, shadowMap.SampleCmpLevelZero(shadowCmp, float3(uv, c), z), farMapKeep(c, edge)), rider);
  }
  return rider;
}

POut main(GrassOut i) {
  POut o;
  shaftAt = shadowDither(i.pos.xy);
  float3 toCam = camPos - i.world;
  const float dist = length(toCam);
  const float3 v = toCam / max(dist, 1e-4);
  o.vel = (i.pos.xy * invRes - jitter * float2(0.5, -0.5)) - screenUv(i.prevClip);
  const float3 n = normalize(i.nrm), gn = normalize(i.gn);
  float3 albedo = toLinear(i.col.rgb) * (1.0 - 0.15 * weather.y);  // (wet: a little darker)
  const float t = i.par.x, open = i.par.y, gloss = i.par.z * (1.0 + 0.8 * weather.y);

  // The sun: the land's shadow there (by the land's own facing), the
  // flecks under a canopy, the clouds'; and down in the sward the leaves
  // round it, more of them in the way the lower the sun.
  const float pixelM = max(length(ddx(i.world)), length(ddy(i.world)));
  float3 canopyLight;
  const float canopy = canopyShade(i.world, canopyLight);
  float sh;
  [branch] if (canopyAt.w > 0.0 && canopy > 0.05) {
    float blocker = 0.0;
    sh = shadowFrom(i.world, gn, i.pos.xy, blocker);
    float k = saturate((blocker * sunDir.y - 4.0) / 3.0) * saturate(canopy * 4.0);
    [branch] if (k > 0.0) {
      float dens = lerp(0.55, 0.25, saturate(canopy / canopyAt.w));
      sh = max(sh, 0.9 * k * sunFlecks(i.world, blocker, dens, dist, pixelM, i.lee));
    }
  } else {
    sh = leafLit(i.world, gn, i.pos.xy);
  }
  if (night < 0.5 && cloudOff < 0.5) sh *= cloudShade(i.world);
  const float depth = saturate((open - 0.4) / 0.6);  // 0 at the foot, 1 at the top of the sward
  sh *= lerp(0.4 + 0.45 * saturate(sunDir.y), 1.0, smoothstep(0.0, 0.7, depth));
  // Contact shadows (contact_cs): the sward isn't in the depth they're
  // marched through, so this is the ground's under it; the leaves take it
  // fully at their foot, by half at their tips (a stone's shadow in a lawn).
  sh *= lerp(contactLit(i.pos.xy), 1.0, 0.5 * depth);

  const float3 skyIn = lerp(skyColor, canopyLight, canopy);
  const float3 ambient = shadeLight(n, skyIn, groundColor * (1.0 - 0.5 * canopy), 1.0 - canopy);
  // (Wrapped a little: a leaf edge on to the sun is still lit by the ones round it.)
  const float ndl = saturate(dot(n, sunDir) * 0.8 + 0.2);
  const float3 sun = sunColor * sh;
  float3 col = albedo * (sun * ndl + ambient * open);
  // Through the leaf: a little from any side, most looking towards the sun.
  const float toward = pow(saturate(dot(-v, sunDir)), 3.0);
  // (Toned as the blades are: world.hlsli grassTip is (1.22, 1.13, 0.84) times the biome's tone.)
  const float3 tone = grassTip.rgb / float3(1.22, 1.13, 0.84);
  // (Its yellow-green greyed as the blades are: grassTip.w, 1 - grassSatOf.)
  const float3 through = lerp(float3(1.15, 1.25, 0.55), float3(1.13, 1.13, 1.13), grassTip.w);
  col += albedo * through * tone * sun * i.col.a * (0.12 + 0.9 * toward) * (1.0 - 0.5 * ndl);
  // The gloss: the sun's glint along the upper leaves, the sky's at a glancing angle.
  col += sunColor * sunSpecular(n, v, sunDir, 0.42) * sh * 0.3 * gloss * t;
  col += skyIn * pow(1.0 - saturate(dot(n, v)), 5.0) * 0.12 * gloss * open;
  const float3 ambientPart = albedo * ambient * open;

  float keep;
  col = throughAir(col, i.world, keep);
  o.col = float4(max(col, 0.0), 1.0);
  o.aux = float4(max(ambientPart, 0.0) * keep, dist);
  return o;
}

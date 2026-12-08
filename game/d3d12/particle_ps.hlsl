// The particles' light (particle_vs.hlsl): lit as the world is (world_ps's
// sun, shadow maps, cloud shadows, sky and ground light, haze), each a
// soft round puff, a hard little fleck or droplet, or a leaf. Blended over
// the scene, premultiplied; no depth written, nothing in the aux target.
#define PARTICLE_PASS 1
#include "world_ps.hlsl"

struct PIn {
  float4 pos : SV_Position;
  float3 world : WORLDPOS;
  float4 col : COLOR;
  float3 side : NORMAL;
  float2 uv : TEXCOORD0;
  nointerpolation float4 misc : TEXCOORD1;
};

float4 main(PIn i) : SV_Target0 {
  float2 q = i.uv;
  float r2 = dot(q, q);
  float kind = i.misc.y;
  float3 toCam = normalize(camPos - i.world);
  float alpha = i.col.a;
  float3 n;
  if (kind < 0.5) {
    // A puff: soft to its edge, wispy, rounded towards the camera.
    float wisp = 0.75 + 0.25 * noise2(q * 2.3 + i.misc.x * 7.0);
    alpha *= saturate(1.0 - r2) * saturate(1.0 - r2) * wisp;
    if (alpha < 0.004) discard;
    n = normalize(i.side * 0.8 + toCam * sqrt(saturate(1.0 - r2)));
  } else if (kind < 1.5) {
    // A fleck: a hard little lump (a ragged edge), or a round droplet.
    float edge = i.misc.w > 0.9 ? 1.0 : 0.8 + 0.2 * noise2(q * 3.0 + i.misc.x * 5.0);
    if (r2 > edge) discard;
    n = normalize(i.side + toCam * sqrt(saturate(1.0 - r2)));
  } else {
    // A leaf (or a petal): an oval coming to a point, the midrib a shade darker.
    float w = 0.62 * sqrt(saturate(1.0 - q.y * q.y)) * (1.0 - 0.25 * q.y);
    if (abs(q.x) > w) discard;
    n = toCam;
    alpha = 1.0;
  }
  float3 albedo = toLinear(i.col.rgb);
  if (kind > 1.5) albedo *= 1.0 - 0.25 * saturate(1.0 - abs(q.x) * 30.0);
  float sh = shadow(i.world, n, i.pos.xy);
  if (night < 0.5 && cloudOff < 0.5) sh *= cloudSun(i.world, camPos, sunDir, time, cloudCut(weather.x));
  // Dust and mist: light wrapped round (light gets in), and bright looking
  // into the sun (forward scattering); a leaf lets the sun through it.
  float ndl = kind < 0.5 ? saturate(dot(n, sunDir) * 0.5 + 0.5) : kind > 1.5 ? abs(dot(n, sunDir)) : saturate(dot(n, sunDir));
  float3 ambient = lerp(groundColor, skyColor, n.y * 0.5 + 0.5);
  float3 col = albedo * (sunColor * ndl * sh + ambient);
  float toward = pow(saturate(dot(-toCam, sunDir)), 6.0);
  if (kind < 0.5) col += albedo * sunColor * sh * toward * 0.8;
  if (kind > 1.5) col += albedo * albedo * sunColor * sh * (0.4 + 1.2 * toward);
  // Wet: the sun's glint off a droplet or a wet clod.
  if (i.misc.w > 0.0) {
    float3 h = normalize(toCam + sunDir);
    col += sunColor * sh * pow(saturate(dot(n, h)), 60.0) * 3.0 * i.misc.w;
  }
  float keepAir;
  col = throughAir(col, i.world, keepAir);  // (the haze, and the weather's mist)
  return float4(max(col, 0.0) * alpha, alpha);
}

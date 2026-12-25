// One shell of a stone's moss (moss_vs): the strands that reach this height,
// lit as world_ps lights the stone beneath, in the moss's own colour there
// (boulderSkin), darker down among them.
#define MOSS_PASS 1
#include "world_ps.hlsl"

static const float kStrand = 0.005;  // metres between strands, close to

POut main(VOut i) {
  POut o;
  o.col = 0, o.aux = 0, o.vel = 0;
  const float t = i.matA.x;
  const float3 root = i.matA.yzw, up = normalize(i.nrm), toCam = camPos - i.world;
  const float dist = length(toCam);
  Grads g;
  g.dx = ddx(i.world) * upscale.x;
  g.dy = ddy(i.world) * upscale.x;
  // The stone's own face, in its own space: strands stand along it.
  const float3 face = normalize(cross(ddx(i.matB), ddy(i.matB)) + 1e-12);
  // Where the moss is, exactly as on the stone (boulderSkin): it thins and shortens towards its edge.
  const float nB = stoneNoise(root, 4.3, 7.0), nC = stoneNoise(root, 11.0, 3.0);
  const float br = stoneNoise(root, 1.6, 0.0) * 0.55 + nB * 0.3 + nC * 0.15;
  const float moss = stoneMoss(up.y, br, smoothstep(0.35, 0.95, i.uv.x), saturate(-i.uv.y - 1.0));
  const float clump = stoneNoise(root, 7.0, 21.0) * 0.6 + nC * 0.4;
  const float cushion = smoothstep(0.05, 0.8, moss) * lerp(0.2, 1.0, smoothstep(0.25, 0.7, clump));
  // The strands: one to a cell, each its own height, tapering. Further off
  // the cells double, so that one is never much under a pixel (two sizes
  // mixed by a dither, so there is no line where they change).
  shaftAt = shadowDither(i.pos.xy);
  const float size = kStrand * exp2(floor(max(log2(dist / 1.5), 0.0) + frac(52.9829189 * frac(dot(floor(i.pos.xy), float2(0.06711056, 0.00583715))))));
  const float3 q = i.matB / size, cell = floor(q);
  float3 off = q - cell - 0.5;
  off -= face * dot(off, face);
  const float own = hash31(cell), lean = hash31(cell + 71.0), turn = hash31(cell + 143.0);
  const float strand = (0.45 + 0.55 * own) * saturate(1.15 - 1.5 * dot(off, off) * 2.0);
  const float tall = cushion * strand;
  [branch] if (t > tall) {
    discard;
    return o;
  }

  const float deep = saturate(t / max(cushion, 0.05));  // 0 among their feet, 1 at their tips
  Surface surf;
  // (The stone's own photo of moss at its root: its yellows and browns.
  // All one green, the moss read as a carpet, CI 360c106a.)
  const uint layer = uint(rocks.z);
  float3 a, sf, nw, mean, meanSf;
  layerMean(layer, mean, meanSf);
  photo(layer, root, g, up, 0.45, dist, a, sf, nw);
  a *= lerp(1.0, clamp(toLinear(mossCol.rgb) / max(mean, 0.01), 0.0, 4.0), mossCol.w);
  a *= lerp(float3(0.62, 0.6, 0.5), float3(1.0, 1.0, 0.95), smoothstep(0.25, 0.75, clump));
  a *= lerp(float3(0.85, 0.8, 0.72), float3(1.0, 1.0, 1.0), smoothstep(0.2, 0.9, moss * (0.6 + 0.6 * nB)));
  a *= lerp(0.75, 1.6, deep) * lerp(0.8, 1.25, own);  // (over 1: what the shade among them takes)
  surf.albedo = a * (1.0 - 0.15 * weather.y);
  surf.n = normalize(up + (float3(own, lean, turn) - 0.5) * 0.7);
  surf.rough = 0.92 * (1.0 - 0.35 * weather.y);
  surf.ao = lerp(0.6, 1.0, deep);
  mossNap = moss;
  o.aux = float4(0, 0, 0, dist);
  o.vel = (i.pos.xy * invRes - jitter * float2(0.5, -0.5)) - screenUv(i.prevClip);
  return lit(i, g, o, surf, surf.albedo, surf.n, up, 0.0, 0.0, 0.0, 0.0, 0.0, false, false, true, toCam, dist);
}

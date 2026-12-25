// The sward (core/grass.h gGrassNew): one patch of thin arching leaves,
// stems and seed heads drawn once per instance, lit by grass_ps. Two vertex
// streams, as grass_vs's: the patch's vertices (core/grass.cpp swardSoup
// says what each carries), and per instance where it stands, its turn,
// height, width, colour and rank, how far it has gone to seed and how much
// dead thatch is in it, and the land's normal there. The wild flowers'
// clumps (flowerSoup, kinds 1 and 2) come through here too.
// drawPad (the per-draw constants) is how far from the camera the last
// leaves have sunk into the ground (kGrassReach).
#include "world.hlsli"
#include "grass.hlsli"

struct GIn {
  float3 pos : POSITION;    // the leaf's foot x, z (metres); y: this point's height, of the instance's
  float4 col : COLOR;       // r, g: the way it arches (x, z); b: a flower's light; a: its dry rank
  float3 side : NORMAL;     // x, z: across to this edge, half the width (metres); y: how far out it has arched
  uint4 mat : MATERIAL;     // x: its slope from upright here (0..255 for 0..2.4 radians)
  float2 uv : TEXCOORD;     // x: how far along it; y: its kind + its rank
  float3 at : POSITION1;    // where the patch stands
  float4 tint : COLOR1;     // its colour (sRGB); a: its rank, for thinning out with distance
  float3 shape : NORMAL1;   // x: turn (radians), y: height (metres), z: width (of 1)
  uint4 imat : MATERIAL1;   // x: gone to seed (high four bits), dead thatch (low four)
  float2 ground : TEXCOORD1;  // the land's normal there, x and z
};

// The wind on a leaf whose foot is at `foot` (world x, z), at time t: how
// far its tip is carried, per metre of its height. Along the wind in the
// gusts that roll over the field (grass.hlsli grassGust: the ground's own
// shimmer far off follows the same waves), and a quick flutter across it.
float2 windAt(float2 foot, float t, float seed, float2 lee) {
  const float quick = sin(t * 5.3 + seed * 41.0 + foot.x * 1.7 + foot.y * 1.1);
  [branch] if (oneWind()) {
    const float k = min(windLow(foot, t, lee) / 7.0, 1.7);
    return windNow.xy * (0.03 + 0.42 * k) + float2(-windNow.y, windNow.x) * (quick * (0.01 + 0.07 * k));
  }
  float g = grassGust(foot, t, lee);
  return kWindDir * (0.05 + 0.34 * g) + float2(-kWindDir.y, kWindDir.x) * quick * (0.02 + 0.07 * g);
}

GrassOut main(GIn v) {
  GrassOut o;
  float reach = drawPad;
  float dist = length(camPos.xz - v.at.xz);
  // Out past a third of the reach the patches thin out, by rank, each
  // sinking into the ground as it goes, none left by the reach itself.
  float thin = saturate((reach - dist) / max(reach - 22.0, 1.0));  // (from 22 m, where the leaves per patch stop falling: core/grass.cpp drawGrass the same)
  float stand = saturate((thin - v.tint.a) * 6.0);

  float kind = floor(v.uv.y + 0.002);
  float rank = saturate((v.uv.y - kind) / 0.99);
  float seeds = float(v.imat.x >> 4) / 15.0, thatch = float(v.imat.x & 15) / 15.0;
  bool fine = kind > 4.5;  // (one of the finer leaves close by)
  bool leaf = kind < 0.5 || fine, stalk = kind > 2.5 && kind < 3.5, head = kind > 3.5 && !fine;
  bool flower = kind > 0.5 && kind < 2.5;
  // A leaf by its rank against how many the distance keeps (the level's
  // mesh holds no more); a stem where the patch has gone to seed.
  float dens = fine ? fineDensity(dist) : swardDensity(dist);
  float show = 1.0;
  if (leaf) show = saturate((dens - rank) * 12.0);
  if (stalk || head) show = saturate((seeds - rank) * 8.0);
  // (The finer ones never a lawn's few centimetres: they are what closes a thin turf.)
  float height = (fine ? max(v.shape.y, 0.11) : v.shape.y) * stand * show;
  // (Each clump's finer leaves all a little taller or shorter: a sward has
  // clumps and hollows, not one even top.)
  const float clump = frac(v.tint.a * 17.3);
  const float tall = fine ? lerp(0.72, 1.04, clump) : 1.0;
  height *= tall;

  float c = cos(v.shape.x), s = sin(v.shape.x);
  float2 foot = float2(c * v.pos.x - s * v.pos.z, s * v.pos.x + c * v.pos.z) * v.shape.z;
  float2 f = v.col.rg * 2.0 - 1.0;
  float2 fw = float2(c * f.x - s * f.y, s * f.x + c * f.y);  // the way it arches, in the world
  float2 sd = float2(c * v.side.x - s * v.side.z, s * v.side.x + c * v.side.z);
  float sl = length(sd);
  float2 across = sl > 1e-6 ? sd / sl : float2(0, 0);  // out to this edge
  // Wide enough to cover a pixel and a bit far off, and wider as the
  // leaves thin out, so the cover stays as thick; and turned to face
  // whoever looks, more the further off (edge on it would be nothing).
  float w0 = fine ? 0.00375 : leaf ? 0.0065 : stalk ? 0.0016 : head ? 0.008 : 0.024;
  float widen = max(leaf && !fine ? pow(max(dens, 0.2), -0.6) : 1.0, min(dist * 0.0008 / w0, leaf ? 5.0 : 4.0));
  if (flower) widen = clamp(1.0 + dist / 9.0, 1.0, 4.0);  // (as grass_vs)
  float2 toCam = camPos.xz - v.at.xz;
  float2 perp = normalize(float2(-toCam.y, toCam.x) + 1e-5);
  if (dot(perp, across) < 0.0) perp = -perp;
  float2 edge = sl > 1e-6 ? normalize(lerp(across, perp, flower ? 0.0 : 0.85 * saturate((dist - 3.0) / 12.0))) : across;
  float2 r = foot + edge * sl * widen * v.shape.z;
  // Standing on the slope: each leaf's foot on the land's plane.
  float3 gn = float3(v.ground.x, sqrt(saturate(1.0 - dot(v.ground, v.ground))), v.ground.y);
  float footY = -(gn.x * foot.x + gn.z * foot.y) / max(gn.y, 0.5);
  float y = v.pos.y * height;
  float3 p = float3(r.x + fw.x * v.side.y * height, footY + y, r.y + fw.y * v.side.y * height);

  // The wind: bent from the foot, the tip most, and it dips as it goes.
  float along = v.uv.x * (stalk || head ? 0.7 : 1.0);
  float2 footW = v.at.xz + foot;
  const float2 lee = windShelter(footW);
  float2 w1 = windAt(footW, time, rank + v.tint.a, lee) * (y * along);
  float2 w2 = windAt(footW, prevTime, rank + v.tint.a, lee) * (y * along);
  float3 q = p;
  p.xz += w1;
  p.y -= dot(w1, w1) / max(2.0 * y, 0.05);
  q.xz += w2;
  q.y -= dot(w2, w2) / max(2.0 * y, 0.05);
  // Brushed aside by the bike (world.hlsli wakePush): turned about the foot
  // away from it, by up to about 70 degrees.
  float3 push = wakePush(v.at, 0.85);
  float lean = length(push);
  if (lean > 0.0) {
    float a = lean * 1.2 * (0.6 + 0.4 * v.uv.x);
    float2 way = push.xz / lean;
    p.xz += way * (y * sin(a));
    q.xz += way * (y * sin(a));
    p.y -= y * (1.0 - cos(a));
    q.y -= y * (1.0 - cos(a));
  }
  p += v.at;
  q += v.at;

  // The leaf's face: square to its own run (upright at the foot, it faces
  // the way it arches; bent over, the sky), turned to whichever side the
  // camera sees, rounded across its width (each edge's normal leans out),
  // then part of the way to the land's own normal: a meadow is lit much as
  // the ground it covers.
  float th = float(v.mat.x) * (2.4 / 255.0);
  float3 face = float3(-fw.x * cos(th), sin(th), -fw.y * cos(th));
  if (flower) face = normalize(float3(fw.x, 0.25, fw.y));
  if (dot(face, camPos - p) < 0.0) face = -face;
  float3 n = normalize(face + float3(across.x, 0.0, across.y) * (sl > 1e-6 ? 0.55 : 0.0));
  o.nrm = normalize(lerp(n, gn, 0.45));
  o.gn = gn;

  // Its colour: the patch's own, each leaf a little lighter or darker;
  // dark and deeper green down at the foot, paler and yellower to the tip.
  // A dead leaf is straw; a stem straw-green, its head tawny.
  float t = v.uv.x;
  float r1 = frac(rank * 7.31 + v.tint.a * 3.7 + (fine ? 0.37 : 0.0)), r2 = frac(rank * 13.7 + v.tint.a * 5.1);
  float luma = dot(v.tint.rgb, float3(0.3, 0.55, 0.15));
  float3 base = v.tint.rgb * (0.9 + 0.22 * r1) * float3(1.0 + 0.08 * (r2 - 0.5), 1.0, 1.0 - 0.1 * (r2 - 0.5));
  float3 col = lerp(base * float3(0.62, 0.68, 0.56), base * float3(1.16, 1.12, 0.84), pow(t, 0.75));
  // A gust shows its pale tips as it lays the field over, as on the land
  // beyond the leaves (world_ps grassGround).
  if (leaf && oneWind()) col *= 1.0 + 0.26 * (grassGust(footW, time, lee) - 0.5) * t;
  float through = 0.7, gloss = 1.0;
  float shade = lerp(0.4, 1.0, pow(saturate(v.pos.y), 0.6));  // how open to the sky, by its height in the sward
  // (Further off a leaf is a pixel or two, and its dark foot and pale tip
  // would only speckle the field: there it goes over to its mean.)
  float farK = 0.7 * saturate((dist - 10.0) / 22.0);
  col = lerp(col, base * 0.93, farK);
  shade = lerp(shade, 0.85, farK);
  if (leaf && v.col.a < thatch * 0.9 + 0.06) {
    col = lerp(col, luma * float3(1.22, 1.08, 0.72) * (0.6 + 0.5 * t), 0.85);
    through = 0.3;
    gloss = 0.3;
  }
  // Close by, where the finer leaves fill the gaps, little light gets down
  // between them: dark low in the sward, so its clumps stand out from one
  // another in full sun too, and its tops a little brighter to make up for
  // it. It goes as they do with distance.
  if (leaf) {
    float deep = lerp(0.5, 1.12, smoothstep(0.0, 0.7, v.pos.y * tall));
    if (fine) deep *= lerp(0.86, 1.08, clump);
    col *= lerp(1.0, deep, fineDensity(dist));
  }
  if (stalk) {
    col = luma * float3(1.08, 1.02, 0.64) * (0.6 + 0.45 * t);
    through = 0.3;
    gloss = 0.4;
  }
  if (head) {
    col = luma * float3(1.3, 1.04, 0.8) * (0.85 + 0.3 * r1);
    through = 0.6;
    gloss = 0.0;
    shade = 1.0;
  }
  if (flower) {
    // (core/grass.cpp flowerSoup: a stalk leafy green, its head the instance's colour, facing the sky.)
    shade = 0.62 + 0.4 * v.col.b;
    through = 0.25;
    gloss = 0.0;
    // (A head's petals each a little lighter or darker; its eye, marked 255 in the dry rank, a daisy's yellow.)
    col = kind > 1.5 ? (v.col.a > 0.9 ? float3(0.86, 0.66, 0.12) : v.tint.rgb * (0.72 + 0.3 * v.col.b)) : float3(0.24, 0.32, 0.12) * shade;
    if (kind > 1.5) {
      o.nrm = normalize(lerp(gn, float3(0, 1, 0), 0.5));
      shade = 1.0;
    }
  }
  o.col = float4(saturate(col), through);
  o.par = float4(t, shade, gloss, 0.0);
  o.world = p;
  o.pos = mul(viewProj, float4(p, 1.0));
  o.prevClip = mul(prevViewProj, float4(q, 1.0)).xyw;
  o.pos.xy += jitter * o.pos.w;
  return o;
}

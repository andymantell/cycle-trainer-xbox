// The sea's and the lakes' own shape and white water, for water_ps. Written
// in the HLSL that also compiles as GLSL with a few #defines, so
// tools/water/preview.js can draw it in a browser without a Windows build:
// float literals, no saturate-only tricks, noise2 from the includer.
//
// - Waves: a dozen trains from 20 m down to a hand's breadth, fanned round
//   the wind, each coming and going in groups, so no crest runs far and
//   nothing repeats. A train too fine for the pixels along its own way
//   fades out, and the slope it had is handed back as roughness.
// - What rough water mirrors: seen low across it, only the waves' near
//   faces show, so it mirrors the sky higher up than a flat sheet would
//   (why a real sea is darker than the sky over it), blurred.
// - Surf: lines of breakers rolling in along a beach, a white wash that
//   heaves round the foot of rocks, both only where the water is open.

struct Waves {
  float2 slope;  // of the waves that show
  float lost;    // the slope variance of those that don't
  float lift;    // how high here, about -1..1 (the big ones)
};

// p: where (metres, x z); gx, gz: how it changes from pixel to pixel;
// wind 0 (glass) .. 1.4 (a blow); longest: the longest wave there's room for.
Waves openWaves(float2 p, float2 gx, float2 gz, float t, float wind, float longest) {
  Waves w;
  w.slope = float2(0.0, 0.0);
  w.lost = 0.0;
  w.lift = 0.0;
  float lambda = 21.0;
  float group = 0.0, wander = 0.0;
  for (int k = 0; k < 12; k++) {
    float fk = float(k);
    // (Fanned out by the golden ratio, the small ones wider: long waves run
    // with the wind, ripples every way.)
    float fan = frac(fk * 0.61803 + 0.27) * 2.0 - 1.0;
    float ang = 0.6 + fan * (0.55 + 0.075 * fk);
    float2 d = float2(cos(ang), sin(ang));
    float kw = 6.2831853 / lambda;
    float room = 1.0 - smoothstep(longest * 0.6, longest * 1.4, lambda);
    float s = (0.050 + 0.0042 * fk) * wind * room;
    float across = (abs(dot(d, gx)) + abs(dot(d, gz))) / lambda;  // of a wave, from pixel to pixel
    float keep = 1.0 - smoothstep(0.16, 0.5, across);
    // Groups, and crests that bend: one noise for each pair of trains.
    if (frac(fk * 0.5) < 0.25) {
      float2 q = p / (lambda * 3.1) - d * (t * 0.35 / sqrt(lambda)) + fk * 11.3;
      float g0 = noise2(q), g1 = noise2(q * 2.3 + 5.7);
      group = g0 * 0.65 + g1 * 0.35;
      wander = (g1 - 0.5) * 5.0 + (g0 - 0.5) * 6.0;
    } else {
      group = 1.0 - group;
      wander = -wander;
    }
    float swell = s * (0.25 + 1.5 * group);
    float ph = dot(d, p) * kw - sqrt(9.81 * kw) * t + wander + fk * 2.4;
    // (Sharper crests than troughs: e to the sine, not the sine.)
    float e = exp(sin(ph) - 1.0);
    w.slope += d * (cos(ph) * e * 1.9 * swell * keep);
    w.lost += (1.0 - keep) * swell * swell * 0.6;
    if (k < 5) w.lift += (e - 0.47) * keep * (0.25 + 1.5 * group) * 0.4;
    lambda *= 0.68;
  }
  return w;
}

// How ruffled the wind has left it here, 0..1: gusts darken a lake in
// drifting patches (cat's paws) with glassy lanes between.
float windPatches(float2 p, float t) {
  float2 q = float2(p.x * 0.83 + p.y * 0.56, p.y * 0.83 - p.x * 0.56);  // (along the wind, across it)
  float n = noise2(float2(q.x * 0.0045 - t * 0.012, q.y * 0.013)) * 0.6 + noise2(float2(q.x * 0.013 - t * 0.03, q.y * 0.034) + 7.7) * 0.4;
  return smoothstep(0.34, 0.64, n);
}

// The normal rough water shows at a low angle: its near faces, tilted
// towards the eye. up: how steeply it's looked down on (v.y).
float3 nearFaces(float3 n, float3 v, float lost) {
  float sig = sqrt(max(lost, 0.0));
  float run = max(length(v.xz), 1e-3);
  float tilt = lost / (max(v.y, 0.0) / run + 0.9 * sig + 1e-4);
  return normalize(n + float3(v.x, 0.0, v.z) / run * tilt);
}

// Broken water's lace: holes opening in white as it thins (cover 0..1).
float lace(float2 p, float t, float cover) {
  float a = noise2(p * 0.9 + float2(t * 0.11, -t * 0.07));
  float b = abs(noise2(p * 2.1 + a * 1.7 + float2(-t * 0.16, t * 0.1)) * 2.0 - 1.0);
  float c = abs(noise2(p * 5.3 - a * 2.0 + float2(t * 0.2, t * 0.13)) * 2.0 - 1.0);
  float tex = 1.0 - (b * 0.6 + c * 0.4);  // 1 along the web's threads
  tex = tex * 0.7 + a * 0.3;
  return smoothstep(1.02 - cover, 1.24 - cover * 0.95, tex);
}

struct Surf {
  float foam;   // how white
  float face;   // the dark, clear front of a wave about to break
  float draw;   // how far the last wave has drawn back down the beach, metres of height
};

// shore: metres to the shore; open 0..1; beach 0..1; p, t as above.
Surf surfAt(float2 p, float shore, float open, float beach, float t, float wind) {
  Surf s;
  s.foam = 0.0;
  s.face = 0.0;
  s.draw = 0.0;
  float force = smoothstep(0.45, 1.0, open);
  if (force <= 0.0 || shore > 90.0) return s;
  float along = noise2(p * 0.021) * 1.5 + noise2(p * 0.06 + 3.1) * 0.45;
  // Lines of breakers, closer together as they come into the shallows.
  float x = sqrt(max(shore, 0.0) + 4.0);
  float ph = x * 0.62 + t * 0.125 + along;
  float id = floor(ph), f = frac(ph);  // f: 0 at a wave's front, on seawards behind it
  float set = noise2(p * 0.033 + id * 9.7);         // which stretch of it is breaking
  float reach = 34.0 + 26.0 * frac(id * 0.618);       // how far out it began to
  float breaking = smoothstep(0.30, 0.55, set + 0.35 * (1.0 - shore / reach)) * (1.0 - smoothstep(reach * 0.6, reach, shore));
  float front = smoothstep(0.0, 0.035, f) * (1.0 - smoothstep(0.05, 0.16, f));
  float trail = smoothstep(0.02, 0.06, f) * (1.0 - smoothstep(0.12, 0.95, f));
  float white = breaking * (front * 1.1 + trail * (0.55 + 0.25 * (1.0 - shore / reach)));
  // The last few metres are always churned: the wash.
  float wash = (1.0 - smoothstep(1.0, 9.0, shore)) * (0.38 + 0.3 * (1.0 - f));
  float sandy = max(white, wash);
  // Round rocks: no lines, a white fringe that heaves in and out.
  float heave = 0.5 + 0.5 * sin(t * 0.75 + noise2(p * 0.05) * 9.0);
  float fringe = (2.5 + 9.0 * noise2(p * 0.045 + 21.0)) * (0.55 + 0.6 * heave);
  float rocky = (1.0 - smoothstep(fringe * 0.25, fringe, shore)) * (0.55 + 0.4 * heave);
  float cover = lerp(rocky, sandy, beach) * force * (0.75 + 0.25 * wind);
  s.foam = lace(p, t, clamp(cover, 0.0, 1.0)) * smoothstep(0.02, 0.2, cover);
  s.face = smoothstep(0.80, 0.97, f) * breaking * beach * force;
  s.draw = beach * force * 0.16 * (0.5 - 0.5 * cos(6.2831853 * frac(t * 0.125 + along + 1.24)));
  return s;
}

// What the water itself is like: the light it takes per metre (sigma) and
// the colour of its depths. tint: the biome's water colour. The sea is
// a greyer, darker shade of that; a lake is darker and greener still (few
// metres to be seen into); and off a moor or out of a wood it runs brown with
// peat (0..1), blue going first, black where it's deep.
void waterBody(float3 tint, float open, float peat, out float3 sigma, out float3 deepTint) {
  float sea = smoothstep(0.65, 0.95, open);
  // (Northern water: silt and plankton hide the sand within a few metres and
  // leave it a cold grey-green, not a lagoon's turquoise.)
  float3 seaS = float3(0.66, 0.44, 0.54);
  float3 lakeS = lerp(float3(0.60, 0.33, 0.44), float3(0.9, 1.5, 2.6), peat);
  float lum = dot(tint, float3(0.25, 0.6, 0.15));
  float3 seaT = lerp(float3(lum, lum, lum) * float3(0.60, 1.0, 0.94), tint, 0.22) * 0.72;
  float3 lakeT = lerp(lerp(float3(lum, lum, lum) * float3(0.62, 0.82, 0.66), tint, 0.3) * 0.45, float3(0.050, 0.030, 0.014), peat);
  sigma = lerp(lakeS, seaS, sea);
  deepTint = lerp(lakeT, seaT, sea);
}

// White horses out on the open sea: a crest breaking here and there.
float whiteHorses(float2 p, float lift, float t, float wind, float open) {
  float blow = smoothstep(0.75, 1.5, wind) * smoothstep(0.7, 1.0, open);
  if (blow <= 0.0) return 0.0;
  // (Along the wind, across it: a crest breaks in a short line across.)
  float2 q = float2(p.x * 0.825 + p.y * 0.565, p.y * 0.825 - p.x * 0.565);
  float n = noise2(float2(q.x * 0.34 - t * 0.55, q.y * 0.13));
  float g = noise2(p * 0.013 + 3.3) * 0.6 + noise2(p * 0.05 - t * 0.05) * 0.4;
  float c = smoothstep(0.87 - 0.12 * blow, 0.99, n * 0.74 + 0.12 * lift + 0.30 * g);
  return c * lace(p * 1.9, t, 0.72) * blow;
}

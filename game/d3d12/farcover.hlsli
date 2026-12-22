// The far land's cover (world_ps; tools/farcover preview compiles this as
// C++ too, so keep to the shared subset: float2/float3, no swizzle writes,
// no out parameters, float literals). Past a couple of hundred metres the
// land is the vertex colour alone, a smooth wash with soft blotches. Real
// country read from miles off has structure (reference photos, Geograph,
// project files realism/refs-far-cover): woods are crowns with shade
// between them, not a dark smudge; valley floors are cut into small fields
// by walls and hedges, with trees along them; bracken and heather lie in
// patches with crisp edges; steep ground is streaked with scree.
// Needs hash21 and noise2 (world_ps).

// look: x fields in the valley floors, y the patches (bracken, heather),
// z lone trees on open ground, w on (1 plus how craggy, 0..1). colA, colB: the patches' colours
// (linear). woods: 0..1, how wooded (the skirt's vertices, terrain.cpp).
// conifer: 1 where the woods are spruce and pine (narrow, pointed, dark).
// foot: a pixel's size on the ground (m). sun: towards the sun.
float3 farCover(float3 p, float3 n, float3 tint, float woods, float foot, float3 sun, float4 look, float3 colA, float3 colB, float conifer) {
  float3 a = tint;
  const float2 q = float2(p.x, p.z);
  // (Fall line: across it the patches' edges and the scree run.)
  float2 fall = float2(n.x, n.z);
  const float steep = length(fall);
  fall = steep > 1e-3 ? fall / steep : float2(1.0, 0.0);
  const float slope = 1.0 - n.y;

  // Broad unevenness, tens to hundreds of metres.
  a *= 0.86 + 0.28 * (noise2(q * 0.011) * 0.6 + noise2(q * 0.037 + 7.1) * 0.4);

  // Patches: bracken on the valley sides, heather on the tops and gentle
  // ground; edges ragged and a few metres soft (the noise's own steepness over a pixel keeps them
  // from shimmering far off).
  if (look.y > 0.0) {
    float2 w = q * 0.016 + float2(noise2(q * 0.005), noise2(q * 0.005 + 3.7)) * 2.2;
    // (Ragged edges: finer noise where a pixel is small enough to show it.)
    const float fine = smoothstep(6.0, 1.5, foot);
    float m = noise2(w) * 0.6 + noise2(w * 2.9 + 1.3) * 0.24 + noise2(w * 8.7 + 4.1) * 0.1 + (noise2(q * 0.21 + 2.3) - 0.5) * 0.14 * fine;
    // (Edges dissolve over a few metres, bushes straggling out and gaps
    // in: crisp, they read as cut-outs or camouflage paint: Xbox 3baf32b.)
    const float e = clamp(foot * 0.006, 0.05, 0.14);
    m += (noise2(q * 0.55 + 7.7) - 0.5) * 0.16 * fine;
    // Inside a patch, clumps a few metres across and lighter, darker
    // stretches: not a flat fill (it read as camouflage paint).
    const float clump = lerp(1.0, 0.72 + 0.56 * noise2(q * 0.27 + 5.1), fine) * (0.82 + 0.36 * noise2(q * 0.045 + 8.3));
    const float tb = 0.63 - 0.14 * smoothstep(0.08, 0.35, slope);
    float br = smoothstep(tb - e, tb + e, m) * smoothstep(0.02, 0.1, slope) * (1.0 - woods);
    float he = smoothstep(0.55 - e, 0.55 + e, 1.0 - m) * smoothstep(0.35, 0.1, slope) * (1.0 - woods);
    a = lerp(a, colA * clump, saturate(br * look.y * 1.3));
    a = lerp(a, colB * lerp(clump, 1.0, 0.4), saturate(he * look.y * 1.1));
    // (The open grass between gets a little of it too.)
    a *= lerp(1.0, 0.9 + 0.2 * noise2(q * 0.19 + 1.7), fine * (1.0 - br) * (1.0 - he));
  }

  // Fields on the flat ground: cells of a hundred metres or so, each a
  // shade of its own, walled or hedged, with a tree here and there along
  // the hedges.
  float hedge = 0.0;
  if (look.x > 0.0) {
    const float flat = smoothstep(0.08, 0.03, slope) * (1.0 - woods);
    if (flat > 0.0) {
      const float S = 105.0;
      float2 c = q / S + float2(noise2(q * 0.01), noise2(q * 0.01 + 5.0)) * 0.35;
      float2 ci = floor(c);
      float d1 = 9.0, d2 = 9.0;
      float id = 0.0;
      for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
          float2 cell = ci + float2(float(i), float(j));
          float2 o = cell + float2(0.15, 0.15) + 0.7 * float2(hash21(cell), hash21(cell + float2(17.0, 3.0)));
          float2 dd = c - o;
          dd = dd * float2(1.0, 1.35);
          float d = dot(dd, dd);
          if (d < d1) {
            d2 = d1;
            d1 = d;
            id = hash21(cell + float2(5.0, 9.0));
          } else if (d < d2) {
            d2 = d;
          }
        }
      // Metres to the boundary (roughly).
      const float edge = (sqrt(d2) - sqrt(d1)) * S * 0.5;
      float3 fc = tint * (0.82 + 0.36 * id);
      if (id > 0.86) fc = lerp(fc, float3(0.36, 0.3, 0.12) * dot(tint, float3(0.33, 0.33, 0.33)) * 3.0, 0.55);  // hay, cut and dry
      a = lerp(a, fc, flat * look.x);
      const float wall = max(1.6, foot);
      hedge = flat * look.x * saturate(1.6 / wall) * (1.0 - smoothstep(0.0, wall, edge));
      a *= 1.0 - 0.55 * hedge;
    }
  }

  // Crowns: in the woods close together, the floor between them in shade;
  // out in the open a lone tree now and then, and its shadow.
  // (A wood's edge ragged, trees straggling out of it, and thinning
  // towards the treeline: its share by noise, not the vertices' smooth
  // ramp, which drew the woods as polygons.)
  // (Wide ramp plus a fine straggle term, so the edge thins out over tens
  // of metres instead of stopping at a line: Xbox 3baf32b read as
  // camouflage cut-outs.)
  const float wild = smoothstep(0.1, 0.9, woods + (noise2(q * 0.02 + 3.3) * 0.55 + noise2(q * 0.09 + 1.1) * 0.25 + noise2(q * 0.35 + 5.7) * 0.2 - 0.5) * 0.9);
  const float dense = max(wild, look.z * (0.04 + 0.5 * hedge));
  if (dense > 0.01 && look.w > 0.0) {
    const float C = lerp(5.5, 4.2, conifer);
    // (Gone into their mean while a crown is still a few pixels: as rows
    // of discs they read as scales, not woods: Xbox 3abf828.)
    const float fade = smoothstep(C * 0.6, C * 0.15, foot);
    float lit = 0.0, cover = 0.0, shadow = 0.0;
    float2 cq = q / C;
    float2 ci = floor(cq);
    for (int j = -1; j <= 1; j++)
      for (int i = -1; i <= 1; i++) {
        float2 cell = ci + float2(float(i), float(j));
        float h = hash21(cell + float2(31.0, 7.0));
        if (h < dense * 0.88) {
          float2 o = cell + float2(0.5, 0.5) + 0.6 * (float2(hash21(cell), hash21(cell + float2(3.0, 11.0))) - float2(0.5, 0.5));
          float r = (0.32 + 0.32 * hash21(cell + float2(9.0, 1.0))) * lerp(1.0, 0.75, conifer);
          float2 dd = (cq - o) / r;
          float d = dot(dd, dd);
          if (d < 1.0) {
            // (A broadleaf crown is a dome; a spruce a cone: lit down one
            // side, dark down the other, brightest at its tip.)
            const float3 dome = float3(dd.x, sqrt(1.0 - d), dd.y);
            const float dl = sqrt(d) + 1e-3;
            const float3 cone = float3(dd.x / dl * 0.8, 0.6, dd.y / dl * 0.8);
            const float3 sn = lerp(dome, cone, conifer);
            const float l = lerp(0.5 + 0.8 * saturate(dot(sn, sun)) * (1.0 - 0.35 * d), (0.3 + 1.0 * saturate(dot(sn, sun))) * (1.0 - 0.45 * d), conifer);
            lit = max(lit, l * (0.8 + 0.4 * hash21(cell + float2(2.0, 5.0))));
            cover = 1.0;
          }
          // (The shadow it casts on the ground, away from the sun.)
          float2 sd = cq - o + float2(sun.x, sun.z) * (0.9 * r / max(sun.y, 0.25));
          shadow = max(shadow, 1.0 - smoothstep(0.7, 1.0, dot(sd, sd) / (r * r)));
        }
      }
    // In the woods the crowns are the trees' own dark green; in the open
    // one darker than the grass round it.
    // (Blended by how wooded, never switched at a threshold: a switch drew
    // a hard line round each wood.)
    const float inWood = smoothstep(0.2, 0.7, wild);
    float3 crown = a * lerp(0.55, 1.0, inWood) * lerp(1.0, 0.62, conifer);
    float3 ground = a * (1.0 - 0.55 * shadow * lerp(0.6, 1.0, wild));
    float3 detail = cover > 0.5 ? crown * lit : ground * lerp(1.0, lerp(0.55, 0.3, conifer), inWood);
    // (Too small to see: the mean of it, so the woods keep their tone.)
    float3 mean = a * lerp(1.0, lerp(0.78, 0.5, conifer), dense);
    a = lerp(mean, detail, fade);
  }

  // Scree and broken rock down the steep ground: streaks along the fall line.
  if (slope > 0.25) {
    float along = dot(q, fall), across = dot(q, float2(-fall.y, fall.x));
    float s = noise2(float2(across * 0.12, along * 0.012)) * 0.7 + noise2(float2(across * 0.4, along * 0.03)) * 0.3;
    float k = smoothstep(0.25, 0.5, slope) * smoothstep(4.0, 1.0, foot / 3.0) * (1.0 - woods);
    a *= lerp(1.0, 0.78 + 0.4 * s, k);
  }
  // Crags (2026-12-22 review: the far hills were smooth, green to the top;
  // in photos of moor, fell and fjord the steep ground breaks out in grey
  // rock): outcrops along the slope's breaks, in bands that keep roughly
  // to the contour (the beds), with fans of pale scree spilling below
  // them. The rock is the land's own tone gone grey and lighter, its faces
  // lit or shaded by which way they look.
  // (look.w: 1 plus how craggy, GroundLook farCrags.)
  const float craggy = saturate(look.w - 1.0);
  if (slope > 0.06 && craggy > 0.0) {
    float along = dot(q, fall), across = dot(q, float2(-fall.y, fall.x));
    // (Bands by height, warped so no line runs level for long.)
    float bed = noise2(float2(across * 0.006, p.y * 0.045 + noise2(q * 0.004) * 3.0));
    float patchy = noise2(q * 0.009 + 31.0) * 0.6 + noise2(q * 0.031 + 5.0) * 0.4;
    // (slope is 1 - n.y: 0.06 about 20 degrees, 0.13 30, 0.29 45. Fells
    // and fjord sides stand at 20-35 degrees from miles off: Xbox 56ca513
    // showed nothing at the first try's 35 degrees up.)
    float wild = smoothstep(0.06, 0.2, slope) * (1.0 - woods);
    float crag = smoothstep(0.55, 0.62, bed * 0.55 + patchy * 0.45 + 0.2 * smoothstep(0.1, 0.35, slope) - 0.2 * (1.0 - craggy)) * wild * smoothstep(0.0, 0.3, craggy);
    // Scree under them: streaks down the fall line, fading downhill.
    float fan = noise2(float2(across * 0.05, along * 0.004)) * 0.6 + noise2(float2(across * 0.17, along * 0.012)) * 0.4;
    float scree = smoothstep(0.6, 0.75, fan * 0.6 + bed * 0.4) * wild * (1.0 - crag) * smoothstep(0.08, 0.22, slope);
    float lum = dot(a, float3(0.3, 0.55, 0.15));
    float3 rock = float3(1.05, 1.03, 1.0) * clamp(lum * 1.7, 0.1, 0.32);
    float face = 0.55 + 0.6 * saturate(dot(float3(fall.x, 0.4, fall.y), sun));
    a = lerp(a, rock * face, crag * 0.9);
    a = lerp(a, rock * 1.12, scree * 0.6);
  }
  return a;
}

// Relief on the land, its rocks and the trail (core/relief.h; the trees'
// bark has its own, bark.hlsli): parallax occlusion mapping on the photo
// materials' height maps, so the stones in a path, the tread of the tyre
// ruts, the clods of mud and the cracks in a boulder stand up from the
// surface and hide what's behind them as the view moves, rather than
// being painted flat on it. Wants world_ps's surfaceTex, aniso, noise2 and
// Grads declared before it.
//
// How: the view's ray is marched down into the surface in world space,
// from a hull reliefDepth/2 above the mesh to as far below it, and where it
// meets the photo's height (of the layer that shows most there, through
// the projection that's laid on most, with sampleNoTile's shift), that
// point is where every photo is then read from (blendedMaterial's p): the
// whole surface's picture moves together, so the colour, normal and the
// patches' edges all line up with the relief. And a short second march
// from there towards the sun says whether the surface's own bumps shade
// it (the stones' shadows on the dirt beside them).
//
// Fades out between reliefOn.z and .w metres (Renderer::reliefReach: 40 m;
// at 12-20 m Andy could see it paused but not in motion), and steps by
// how far the relief can shift on screen, so a pixel that moves less
// than one costs nothing.

struct ReliefRay {
  float3 p;       // where the ray met the surface
  float depth;    // how far below the hull it met it (m)
  float D;        // the relief's whole depth here (m; 0: none)
  float layer, lo, invR, scale;
  float2 oa, ob;  // sampleNoTile's two shifts here, and how far between them
  float b;
  uint axis;      // the projection: 0 x, 1 y (from above), 2 z
};

// The photo's height at q, 0 (deepest) .. 1 (highest), normalised to its
// layer's range (core/relief.h).
float reliefHeight(ReliefRay r, float3 q, Grads g) {
  float2 uv, gx, gy;
  [flatten] if (r.axis == 0) {
    uv = float2(q.z, -q.y), gx = float2(g.dx.z, -g.dx.y), gy = float2(g.dy.z, -g.dy.y);
  } else if (r.axis == 1) {
    uv = q.xz, gx = g.dx.xz, gy = g.dy.xz;
  } else {
    uv = float2(q.x, -q.y), gx = float2(g.dx.x, -g.dx.y), gy = float2(g.dy.x, -g.dy.y);
  }
  uv *= r.scale, gx *= r.scale, gy *= r.scale;
  float h = 0.0;
  [branch] if (r.b < 0.999) h = surfaceTex.SampleGrad(aniso, float3(uv + r.oa, r.layer), gx, gy).g;
  [branch] if (r.b > 0.001) {
    float h1 = surfaceTex.SampleGrad(aniso, float3(uv + r.ob, r.layer), gx, gy).g;
    h = r.b < 0.999 ? lerp(h, h1, r.b) : h1;
  }
  return saturate((h - r.lo) * r.invR);
}

// The relief at p: which layer, and the march. weights as blendedMaterial
// has them; n the surface's own (smoothed) normal; scaleD how much of the
// layer's depth. Returns the ray with D 0 where there's none.
ReliefRay reliefMarch(float4 wa, float3 wb, float3 p, Grads g, float3 n, float3 toCam, float dist, float scaleD) {
  ReliefRay r = (ReliefRay)0;
  r.p = p;
  float fade = 1.0 - smoothstep(reliefOn.z, reliefOn.w, dist);
  [branch] if (fade <= 0.0) return r;
  // The slot that shows most (as blendedMaterial picks it, without its ragged edge).
  float wts[7] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z};
  uint slot = 0;
  float best = -1.0;
  [unroll] for (uint k = 0; k < 7; k++)
    if (wts[k] > best) {
      best = wts[k];
      slot = k;
    }
  const float4 A = slotA[slot], B = slotB[slot];
  // Its patches' photo where they cover the most of it (material()'s noise).
  float layer = A.x, scale = matScale[slot / 4][slot % 4];
  [branch] if (A.y >= 0.0) {
    float patchMul = slot == 4 ? 1.0 : 1.0 - saturate(wb.x * 2.5);
    [branch] if (patchMul > 0.01) {
      float2 q = p.xz * A.w + float2(slot * 13.7, slot * 5.3);
      float f = noise2(q) * 0.6 + noise2(q * 2.7 + 9.1) * 0.28 + noise2(q * 9.0 + 3.3) * 0.12;
      float t = lerp(0.72, 0.28, A.z * patchMul) + 0.4 * (1.0 - patchMul);
      if (f > t) layer = A.y, scale = B.z;
    }
  }
  // (Past 40 m the photo's wider read, 3.7 times the size, is most of
  // what shows (world_ps photo()): the march follows it.)
  if (dist > 40.0) scale *= 0.27;
  const uint li = uint(layer);
  [branch] if (li >= kReliefLayers) return r;
  const float4 L = reliefLayer[li];
  r.D = L.x * scaleD * fade;
  [branch] if (r.D <= 1e-4) return r;
  r.layer = layer, r.lo = L.y, r.invR = L.z, r.scale = scale;
  // The projection laid on most (triplanar()'s, by the smoothed normal).
  float3 an = abs(n);
  r.axis = an.y >= an.x && an.y >= an.z ? 1u : (an.x >= an.z ? 0u : 2u);
  // sampleNoTile's shifts, fixed over the march (they change over a tile or two).
  {
    float2 uv0 = (r.axis == 0 ? float2(p.z, -p.y) : r.axis == 1 ? p.xz : float2(p.x, -p.y)) * scale;
    float k = noise2(uv0 * 0.45) * 8.0;
    float i = floor(k), f = frac(k);
    r.oa = frac(sin(float2(3.0, 7.0) * i) * 43.17), r.ob = frac(sin(float2(3.0, 7.0) * (i + 1.0)) * 43.17);
    r.b = smoothstep(0.2, 0.8, f);
  }
  float3 v = toCam / dist;
  float vn = dot(v, n);
  [branch] if (vn <= 0.03) {
    r.D = 0.0;
    return r;
  }
  vn = max(vn, 0.3);  // (glancing: no further along than this, or the stones smear into streaks: Xbox f08dc17, Alpine path at 8-14 m)
  // How far the picture can move, in pixels: steps by that, none under one.
  const float pixelM = max(max(length(g.dx), length(g.dy)), 1e-5);
  const float tMax = r.D / vn;
  const float shiftPx = tMax * sqrt(saturate(1.0 - vn * vn)) / pixelM;
  [branch] if (shiftPx < 1.0) {
    r.D = 0.0;
    return r;
  }
  const int steps = int(clamp(shiftPx * 0.5, 3.0, 16.0));
  // From the hull (D/2 above the mesh, towards the camera) down the ray.
  const float3 start = p + v * (0.5 * r.D / vn);
  const float dt = tMax / steps;
  float gapPrev = -(1.0 - reliefHeight(r, start, g)) * r.D;  // (the ray's depth less the surface's: below 0, above it)
  float tHit = tMax;
  [branch] if (gapPrev >= 0.0) {
    tHit = 0.0;
  } else {
    [loop] for (int s = 1; s <= steps; s++) {
      float tn = dt * s;
      float gap = tn * vn - (1.0 - reliefHeight(r, start - v * tn, g)) * r.D;
      if (gap >= 0.0) {
        tHit = (tn - dt) + dt * (-gapPrev) / max(gap - gapPrev, 1e-6);
        break;
      }
      gapPrev = gap;
    }
  }
  r.p = start - v * tHit;
  r.depth = tHit * vn;
  return r;
}

// How much of the sun the surface's own bumps leave on the ray's point,
// 0..1: a march from it towards the sun, up to where it leaves the hull.
float reliefShadow(ReliefRay r, Grads g, float3 n, float3 l) {
  [branch] if (reliefOn.y < 0.5 || r.D <= 1e-4 || r.depth <= 1e-4) return 1.0;
  const float ln = dot(l, n);
  [branch] if (ln <= 0.05) return 1.0;  // (the sun's own n.l has it dark already)
  const float sMax = r.depth / ln;
  float occ = 0.0;
  [unroll] for (int s = 1; s <= 4; s++) {
    float sn = sMax * (s / 4.0);
    float rayDepth = r.depth - sn * ln;
    float surface = (1.0 - reliefHeight(r, r.p + l * sn, g)) * r.D;
    // (Softened: a stone just over the ray shades a little, one well over it fully.)
    occ = max(occ, saturate((rayDepth - surface) / (0.2 * r.D)) * (1.0 - 0.15 * s));
  }
  return 1.0 - occ;
}

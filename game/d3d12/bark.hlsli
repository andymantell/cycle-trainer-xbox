// The trees' bark at full size (core/bark.h): which strip of a plant atlas
// a texel is in, where it lies on the full-size scan, and the relief's
// march. Shared by world_ps (the picture) and prepass_ps (the silhouette's
// cut). Wants surfaceTex (the photo materials' r roughness, g height,
// b occlusion) and the aniso sampler declared before it.

// Full-size bark fades in over the atlas's strip kBarkNear .. kBarkFar
// (the same picture, 30 times finer round the trunk), and the relief
// within kPomNear .. kPomFar.
static const float kBarkNear = 30.0, kBarkFar = 45.0, kPomNear = 9.0, kPomFar = 14.0;

// The bark strip (core/bark.h) of plant layer `layer` that uv lies in, or
// -1. Most atlases have none, and the trees' up to five.
int barkStrip(uint layer, float2 uv) {
  uint b = (barkIndex[layer >> 3][(layer >> 1) & 3] >> ((layer & 1) * 16)) & 0xffff;
  uint first = b & 255, count = (b >> 8) & 127;  // (the top bit: leafEdgeCut)
  int found = -1;
  for (uint k = 0; k < count; k++) {
    float4 r = bark[(first + k) * 2];
    if (all(uv >= r.xy) && all(uv < r.zw)) found = int(first + k);
  }
  return found;
}

// Where a texel of a strip lies on its scan, mapped exactly as
// tools/plants/build_utah.py scan_bark laid the scan into the strip (its
// whole width once round the trunk), and the scan's uv's gradients across
// the surface (world metres; the cotangent frame, unnormalised).
struct BarkMap {
  float2 suv, dsx, dsy;  // on the scan; its screen derivatives
  float3 gu, gv;
  float4 p;              // layer, rows (below 0: grey), relief depth (m), colour scale (asuint)
};
BarkMap barkMap(int strip, float2 uv, float2 duvx, float2 duvy, float3 dx, float3 dy, float3 n) {
  BarkMap m;
  float4 r = bark[strip * 2];
  m.p = bark[strip * 2 + 1];
  float2 span = 1.0 / (r.zw - r.xy);
  float2 sc = float2(span.x, span.y * abs(m.p.y));
  m.suv = (uv - r.xy) * sc;
  m.dsx = duvx * sc, m.dsy = duvy * sc;
  float3 dp2perp = cross(dy, n), dp1perp = cross(n, dx);
  float det = dot(dx, dp2perp);
  float invDet = abs(det) > 1e-12 ? 1.0 / det : 0.0;
  m.gu = (dp2perp * m.dsx.x + dp1perp * m.dsy.x) * invDet;
  m.gv = (dp2perp * m.dsx.y + dp1perp * m.dsy.y) * invDet;
  return m;
}

// The relief: parallax occlusion mapping on a round limb. The view's ray
// is marched down into the bark from the hull (the mesh, at the bark's
// outermost), 5-12 steps by how slantwise it looks, its depth taken from
// the hull curving away round the trunk (radius from the scan's width,
// which goes once round), and the crossing refined between the last two
// steps. Near the limb's outline the ray can leave the hull again before
// it meets any bark: then it returns false, and the pre-pass cuts the
// pixel, so the furrows notch the trunk's silhouette (silhouette POM).
// m.suv: where it met the bark. cutOnly (the pre-pass): only the march's
// answer is wanted, so where the ray can't leave the hull (all but a thin
// band along the outline) it returns at once, without reading the scan.
bool barkMarch(inout BarkMap m, float3 n, float3 toCam, float dist, bool cutOnly) {
  float lu = length(m.gu);
  float wraps = float(1u << (asuint(m.p.w) >> 30));  // (times the strip goes round)
  float R = wraps / (6.2831853 * max(lu, 1e-4));  // (the strip's width is the girth, or that over wraps)
  // (No deeper than a tenth of the limb's radius: the same scan goes up
  // into the branches, where an oak's furrows would eat them away.)
  float relief = min(m.p.z, 0.1 * R) * (1.0 - smoothstep(kPomNear, kPomFar, dist));
  if (relief <= 1e-4) return true;
  float3 v = toCam / dist;
  float vn = max(dot(v, n), 0.02);
  float va = lu > 1e-6 ? dot(v, m.gu) / lu : 0.0;  // the view's slant round the limb
  float curve = va * va / (2.0 * R);               // the hull's fall below the tangent, per metre^2 along the ray
  // The ray reaches the bark's deepest, or leaves the hull first.
  float tDeep = relief / vn;
  float tOut = curve > 1e-6 ? vn / curve : 1e6;
  bool leaves = tOut < tDeep;
  if (cutOnly && !leaves) return true;
  float tMax = min(tDeep, tOut);
  float2 uvPerT = -float2(dot(m.gu, v), dot(m.gv, v));
  int steps = int(lerp(12.0, 5.0, saturate(vn)));
  float dt = tMax / steps;
  float layer = m.p.x;
  float t = 0.0;
  float gapPrev = -(1.0 - surfaceTex.SampleGrad(aniso, float3(m.suv, layer), m.dsx, m.dsy).g) * relief;
  if (gapPrev >= 0.0) return true;
  [loop] for (int s = 1; s <= steps; s++) {
    float tn = dt * s;
    float rayDepth = tn * vn - tn * tn * curve;
    float below = (1.0 - surfaceTex.SampleGrad(aniso, float3(m.suv + uvPerT * tn, layer), m.dsx, m.dsy).g) * relief;
    float gap = rayDepth - below;
    if (gap >= 0.0) {
      float th = (tn - dt) + dt * (-gapPrev) / max(gap - gapPrev, 1e-6);
      m.suv += uvPerT * th;
      return true;
    }
    gapPrev = gap;
    t = tn;
  }
  m.suv += uvPerT * t;
  return !leaves;
}

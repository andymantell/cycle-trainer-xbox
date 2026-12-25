// Bounced light (global illumination), at quarter size: screen-space
// indirect diffuse with a visibility bitmask (Therrien, Levesque and
// Gilet, "Screen Space Indirect Lighting with Visibility Bitmask", 2023),
// on the slices and horizon angles of ao_cs's GTAO.
//
// For a few slices round the view ray, marching out a few metres each way
// across the screen, every point it lands on is an occluder of some
// thickness: it hides the arc of directions from its front to its back
// (32 sectors a slice, a bit each). Where it hides sky that nothing nearer
// hid yet, its own light (the scene as lit, this frame) comes in instead,
// cosine weighted. So under the trees the shade loses the blue-grey of a
// sky it can't see and takes the green of the leaves over it, lit by the
// sun from above, and the sunlit ground lights the trunks and the rider
// warm from below. Unlike the horizon alone, a thin trunk hides only the
// sky right behind it.
//
// The world's shade light (world_ps: the hemisphere of the biome's sky and
// ground colours) is what this corrects, in the resolve (resolve_cs):
// it keeps the share of it this point still sees (visibility) and adds the
// bounce as a share of it (bounce / that hemisphere's light at this
// normal), so the full-size picture keeps its own normals' detail.
//
//   a: the full-size texel (xy), tan of half the field of view (x, y)
//   b: reach (m), fade from, fade out (m), full-size pixels per metre at 1 m
//   c: this target's size (xy), thickness (m), the bounce's strength
//   d: xyz the camera's right, up and forward's world y (for the normal's)
//   e: the biome's shade light from the sky (rgb, as world_ps's skyColor)
//   f: and from the ground (rgb, groundColor)
//   xa: the sky's side towards the sun (rgb, world.hlsli skySide)
//   xc, xd: halves in pairs, where the camera is in the sky field (sky_field.hlsli; all 0: it is off):
//       its right and up (world), its place from the grid's corner (x, z), its height from the land map's
//       top, that map's depth, 1 / the grid's span, on
//   xb: the sun's bearing, level, in the camera's frame (right, up, forward)
// t0: aux (distance in alpha), t1: the scene's light.
// t2, t3: the sky field; t4: the land under it (depth).
// Out u0: rgb the bounce over the hemisphere's light, a the visibility;
// u1: r the distance (for the blur and the resolve's upsampling).
#define tex2 tex2Flat  // (3D here)
#define tex3 tex3Flat
#include "post_cs.hlsli"
#undef tex2
#undef tex3
#include "sky_field.hlsli"
Texture3D<float4> skyVis : register(t2);
Texture3D<float4> skyLit : register(t3);
RWTexture2D<float4> out0 : register(u0);
RWTexture2D<float4> out1 : register(u1);

static const float PI = 3.14159265;
static const float HALF_PI = 1.5707963;
static const uint kSectors = 32;

float2 halves(float f) {
  const uint u = asuint(f);
  return float2(f16tof32(u), f16tof32(u >> 16));
}
float2 fullSize() { return 1.0 / a.xy; }

float3 posAt(int2 ip) {
  float dist = tex0.Load(int3(ip, 0)).a;
  float2 uv = (float2(ip) + 0.5) * a.xy;
  float3 ray = float3((uv.x * 2.0 - 1.0) * a.z, (1.0 - uv.y * 2.0) * a.w, 1.0);
  return normalize(ray) * dist;
}
float3 posClamped(float2 px) { return posAt(int2(clamp(px, 0.0, fullSize() - 1.0))); }

// GTAO's cosine-weighted arc from 0 to h in the slice (n the normal's
// angle), signed: the measure of directions in [h0, h1] is S(h1) - S(h0).
float arcS(float h, float n) {
  float a0 = 0.25 * (-cos(2.0 * h - n) + cos(n) + 2.0 * h * sin(n));
  return h >= 0.0 ? a0 : -a0;
}

// Sectors [lo, hi) of 32, from fractions 0..1 of the hemisphere.
uint sectorMask(float lo, float hi) {
  uint first = min(uint(lo * kSectors), kSectors - 1);
  uint count = uint(ceil((hi - lo) * kSectors));
  if (count == 0) return 0;
  uint bits = count >= kSectors ? 0xFFFFFFFFu : ((1u << count) - 1u);
  return bits << first;
}

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= uint2(c.xy))) return;
  const int2 full = int2(id.xy) * 4 + 1;  // the full-size pixel this one stands for
  const float3 P = posAt(int2(min(float2(full), fullSize() - 1.0)));
  const float dist = length(P);
  out1[id.xy] = float4(dist, 0, 0, 0);
  if (dist > b.z || dist <= 0.0) {
    out0[id.xy] = float4(0, 0, 0, 1);
    return;
  }
  const float3 V = -P / dist;
  float3 l = posClamped(full + float2(-1, 0)), r = posClamped(full + float2(1, 0));
  float3 u = posClamped(full + float2(0, -1)), dn = posClamped(full + float2(0, 1));
  float3 dx = abs(r.z - P.z) < abs(P.z - l.z) ? r - P : P - l;
  float3 dy = abs(dn.z - P.z) < abs(P.z - u.z) ? dn - P : P - u;
  float3 N = normalize(cross(dx, dy));
  if (dot(N, V) < 0.0) N = -N;

  // The hemisphere's light at this normal, as world_ps had it.
  const float ny = dot(N, d.xyz);
  float3 hemi = max(lerp(f.rgb, e.rgb, ny * 0.5 + 0.5) + xa.rgb * dot(N, xb.xyz), 0.0);
  // Or as the sky field had it there, and how much of that light it has
  // already given to what stands round here: that isn't to be taken away
  // (nor put back) a second time.
  float had = 0.0;
  const float2 on = halves(xd.y);
  [branch] if (on.y > 0.5) {
    const float2 h0 = halves(xc.x), h1 = halves(xc.y), h2 = halves(xc.z), h3 = halves(xc.w), h4 = halves(xd.x);
    const float3 right = float3(h0, h1.x), up = float3(h1.y, h2), fwd = cross(up, right);
    const float3 Nw = N.x * right + N.y * up + N.z * fwd;
    const float3 q = float3(h3.x, h4.x, h3.y) + P.x * right + P.y * up + P.z * fwd + Nw * float3(1.0, 0.3, 1.0);
    const float2 uv = q.xz * on.x;
    const float edge = saturate(min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * 10.0 - 0.2);
    [branch] if (edge > 0.0) {
      const float over = q.y + tex4.SampleLevel(linearClamp, uv, 0).r * h4.y;
      const float3 at = float3(uv, skyLayerAt(over));
      float4 v;
      float3 lit;
      skyUnpack(skyVis.SampleLevel(linearClamp, at, 0), skyLit.SampleLevel(linearClamp, at, 0), v, lit);
      const float in_ = edge * (1.0 - smoothstep(kSkyTop, kSkyTop * 1.25, over));
      const float3 there = fieldLight(v, lit, Nw, e.rgb, f.rgb, xa.rgb, dot(N, xb.xyz));
      hemi = lerp(hemi, there, in_);
      had = hiddenShare(v, Nw) * in_;
    }
  }

  float radiusPx = min(b.x * b.w / P.z, fullSize().y * 0.35);
  if (radiusPx < 3.0) {
    out0[id.xy] = float4(0, 0, 0, 1);
    return;
  }
  uint2 q = id.xy & 3;
  static const float kOrder[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
  const float turn = (kOrder[q.y * 4 + q.x] + 0.5) / 16.0;
  const float jitter = frac(52.9829189 * frac(dot(float2(id.xy), float2(0.06711056, 0.00583715))));
  const float thickness = c.z * (1.0 + P.z * 0.02);

  const int kSlices = 2, kSteps = 8;
  float vis = 0.0;
  float3 bounce = 0.0;
  [unroll] for (int s = 0; s < kSlices; s++) {
    const float phi = (float(s) + turn) * PI / float(kSlices);
    const float2 omega = float2(cos(phi), -sin(phi));  // on screen, y down
    const float3 dirV = float3(cos(phi), sin(phi), 0.0);
    const float3 ortho = dirV - dot(dirV, V) * V;
    const float3 axis = normalize(cross(dirV, V));
    const float3 projN = N - axis * dot(N, axis);
    const float projLen = length(projN);
    const float cosN = saturate(dot(projN, V) / max(projLen, 1e-4));
    const float n = (dot(ortho, projN) < 0.0 ? -1.0 : 1.0) * acos(cosN);
    const float lo = n - HALF_PI;
    uint hidden = 0;
    float hiddenW = 0.0;
    [unroll] for (int side = 0; side < 2; side++) {
      const float sgn = side == 0 ? 1.0 : -1.0;
      [loop] for (int k = 0; k < kSteps; k++) {
        float t = (float(k) + jitter) / float(kSteps);
        float2 px = float2(full) + sgn * omega * max(t * t * radiusPx, float(k) + 1.5);
        if (any(px < 0.0) || any(px > fullSize() - 1.0)) break;  // off the screen: nothing known
        int2 ip = int2(px);
        float3 S = posAt(ip);
        float3 delta = S - P;
        float len = length(delta);
        if (len > b.x || len < 1e-3) continue;
        // The occluder's front and back (thickness further from the camera),
        // as angles from the view ray in the slice, then as fractions of
        // the hemisphere round the normal.
        float3 back = delta - V * thickness;
        float hf = acos(clamp(dot(delta / len, V), -1.0, 1.0));
        float hb = acos(clamp(dot(normalize(back), V), -1.0, 1.0));
        float2 ang = sgn > 0.0 ? float2(hf, hb) : float2(-hb, -hf);
        ang = clamp(ang, lo, n + HALF_PI);
        float2 fr = (ang - lo) / PI;
        uint m = sectorMask(fr.x, fr.y);
        uint fresh = m & ~hidden;
        if (fresh == 0) continue;
        // Its share of the cosine-weighted hemisphere: the arc it covers,
        // times the part of it no nearer occluder already hid.
        float w = projLen * (arcS(ang.y, n) - arcS(ang.x, n)) * float(countbits(fresh)) / float(max(countbits(m), 1u));
        float3 L = tex1.Load(int3(ip, 0)).rgb;
        L *= rcp(1.0 + max(max(L.r, L.g), L.b) * 0.25);  // (a glint mustn't light the woods)
        bounce += L * w;
        hiddenW += w;
        hidden |= m;
      }
    }
    vis += projLen * (arcS(n + HALF_PI, n) - arcS(lo, n)) - hiddenW;
  }
  vis /= float(kSlices);
  bounce /= float(kSlices);
  // Faded out with distance from the camera, back to the plain hemisphere.
  const float fade = smoothstep(b.y, b.z, dist);
  vis = lerp(saturate(vis), 1.0, fade);
  // (What the sky field knew of: most of the screen's occlusion up to that
  // much is the same things seen again; the bounce goes with what is left.)
  const float left = lerp(vis, saturate(vis / max(1.0 - had, 0.05)), 0.8);
  bounce *= saturate((1.0 - left) / max(1.0 - vis, 1e-3));
  vis = left;
  float3 gain = bounce * c.w / max(hemi, 1e-3);
  gain = min(gain * (1.0 - fade), 4.0);
  out0[id.xy] = float4(gain, vis);
}

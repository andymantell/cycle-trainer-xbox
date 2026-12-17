// Contact shadows: the short shadows where things meet the ground and each
// other, which the sun's shadow maps are too coarse to draw (their texels
// are 2-10 cm near the rider and far more further off, and their filter
// and bias soften and lift what's left). Without them a stone, a stump, a
// root or a fern sits on the land rather than in it, and the shade under
// a rock's lip or in a wall's joints is missing.
//
// After the depth pre-pass and before the lit pass (renderer.cpp, 2.): for
// each pixel, a short ray from the point it shows towards the sun, through
// the depth buffer in a few steps; if anything in front of the ray (closer
// to the camera, but not by more than a thickness) covers it, the point is
// in shadow. The lit pass (world_ps, grass_ps) multiplies its sunlight by
// the result. After Bend Studio's screen-space shadows (Days Gone) and the
// contact shadows of Unreal and others; a plain linear march here.
//
// The ray's length grows with distance (a pebble's shadow is a few
// centimetres, a boulder's half a metre; further off the maps are coarser
// and only longer misses show), the march starts a jittered fraction of a
// step in, and the temporal antialiasing smooths that over a few frames.
//
// t0: the depth buffer (R32_FLOAT view; Direct3D's 0..1 of an OpenGL
// projection with near n, far f).
//   a: texel (xy), tan of half the field of view (x, y)
//   b: near, far (m), the ray's length per metre of distance, its least (m)
//   c: the sun in view space (x right, y up, z forward), unit; w its most (m)
//   d: x fade from, y fade to (m from the camera), z the frame (for the jitter), w the thickness per metre of the ray
// u0: 1 lit, 0 in a contact shadow.
#include "post_cs.hlsli"
RWTexture2D<unorm float> out0 : register(u0);

static const int kSteps = 12;

float viewZ(float d) {
  const float n = b.x, f = b.y;
  return 2.0 * f * n / ((f + n) - (d * 2.0 - 1.0) * (f - n));
}

[numthreads(GROUP, GROUP, 1)] void main(uint3 id : SV_DispatchThreadID) {
  const float2 size = 1.0 / a.xy;
  if (any(float2(id.xy) >= size)) return;
  const float dep = tex0.Load(int3(id.xy, 0)).r;
  float lit = 1.0;
  [branch] if (dep < 1.0) {
    const float z = viewZ(dep);
    [branch] if (z < d.y) {
      const float2 uv = (float2(id.xy) + 0.5) * a.xy;
      const float3 P = float3((uv.x * 2.0 - 1.0) * a.z, (1.0 - uv.y * 2.0) * a.w, 1.0) * z;
      const float3 L = c.xyz;
      const float len = clamp(z * b.z, b.w, c.w);
      // Off the surface a little first (no normal here: along the ray), so
      // a sunlit slope doesn't shadow itself through the buffer's own steps.
      const float3 O = P + L * (0.015 + 0.0015 * z);
      const float thick = max(0.25, len * d.w);
      // How much the depth changes from one pixel to the next here: ground
      // seen at a glancing angle changes by tens of centimetres a pixel
      // further off, and a ray sampled between pixels would find itself
      // "behind" the ground it lies on. Hits must be deeper than that.
      // (Each way, the nearer of the two neighbours: so the edge of a stone
      // next to the ground doesn't count as the ground's slope.)
      const int2 ip = int2(id.xy), top = int2(size) - 1;
      const float zl = viewZ(tex0.Load(int3(max(ip - int2(1, 0), 0), 0)).r);
      const float zr = viewZ(tex0.Load(int3(min(ip + int2(1, 0), top), 0)).r);
      const float zu = viewZ(tex0.Load(int3(max(ip - int2(0, 1), 0), 0)).r);
      const float zd = viewZ(tex0.Load(int3(min(ip + int2(0, 1), top), 0)).r);
      const float slope = min(max(min(abs(zl - z), abs(zr - z)), min(abs(zu - z), abs(zd - z))), thick);
      // (Interleaved gradient noise, turned each frame.)
      const float jit = frac(52.9829189 * frac(dot(float2(id.xy) + d.z * 5.588238, float2(0.06711056, 0.00583715))));
      float hit = 0.0;
      [loop] for (int i = 0; i < kSteps; i++) {
        const float t = (float(i) + jit) / float(kSteps) * len;
        const float3 Q = O + L * t;
        if (Q.z <= b.x) break;
        const float2 q = float2(Q.x / (Q.z * a.z), Q.y / (Q.z * a.w));
        const float2 quv = float2(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
        if (any(quv <= 0.0) || any(quv >= 1.0)) break;
        const float sz = viewZ(tex0.Load(int3(int2(quv * size), 0)).r);
        const float dz = Q.z - sz;  // how far behind what the buffer shows there the ray is
        // (Behind it by more than the buffer's own slope there, and not so
        // far that it's only passing behind something well in front.)
        if (dz > 0.01 + 0.002 * Q.z + slope && dz < thick) {
          // Softer towards the ray's far end: the shadow fades out rather than stopping dead.
          hit = 1.0 - 0.6 * (t / len);
          break;
        }
      }
      // Faded out with distance, and towards the screen's edges (where rays leave the buffer).
      const float fade = 1.0 - smoothstep(d.x, d.y, z);
      const float2 e = min(uv, 1.0 - uv);
      const float edge = saturate(min(e.x, e.y) * 20.0);
      lit = 1.0 - hit * fade * edge;
    }
  }
  out0[id.xy] = lit;
}

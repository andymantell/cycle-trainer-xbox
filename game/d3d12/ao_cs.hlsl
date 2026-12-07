// Ambient occlusion, at half size: how much of the sky each point sees,
// with "ground truth ambient occlusion" (Jimenez, Wu, Pesce and Jarabo,
// "Practical Real-Time Strategies for Accurate Indirect Occlusion", 2016),
// laid out after Intel's XeGTAO. For a few slices round the view ray it
// finds the highest horizon each side within a radius in metres, and
// integrates the visible arc, cosine weighted, against the surface's normal.
// The slices' angle turns over a 4 x 4 tile of pixels (ao_blur_ps averages
// that tile away). A compute pass (one thread per half-size texel). It reads
// either the finished scene's distances from the camera (the aux target's
// alpha, world_ps) or, on the compute queue while the lit scene is drawn,
// the depth pre-pass's depths (Renderer::frame, aoFromPrepass), which it
// takes to distances along the view ray with the near and far planes.
//
//   a: the full-size texel (xy), tan of half the field of view (x, y)
//   b: radius (m), fade from, fade out (m), full-size pixels per metre at 1 m
//   c: this target's size (xy); the near and far planes (zw) when t0 holds
//      depths (0: t0 holds distances in alpha)
// Out: r visibility (1 open, 0 shut), g the distance (for the blur).
#include "post_cs.hlsli"
RWTexture2D<float4> out0 : register(u0);

static const float PI = 3.14159265;
static const float HALF_PI = 1.5707963;

float3 posAt(float2 px) {
  float2 size = 1.0 / a.xy;
  int2 ip = int2(clamp(px, 0.0, size - 1.0));
  float4 t = tex0.Load(int3(ip, 0));
  float2 uv = (float2(ip) + 0.5) * a.xy;
  float3 ray = float3((uv.x * 2.0 - 1.0) * a.z, (1.0 - uv.y * 2.0) * a.w, 1.0);
  [branch] if (c.w > 0.0) {
    // A depth (D3D, 0 near to 1 far, from an OpenGL-style projection):
    // d = f / (f - n) - f n / ((f - n) z), so z = f n / (f - d (f - n)).
    float z = c.z * c.w / max(c.w - t.r * (c.w - c.z), 1e-6);
    return ray * z;
  }
  return normalize(ray) * t.a;
}

float4 occlusion(uint2 id) {
  float2 full = float2(id) * 2.0;  // the full-size pixel this one stands for
  float3 P = posAt(full);
  float dist = length(P);
  if (dist > b.z || dist <= 0.0) return float4(1, dist, 0, 1);
  float3 V = -P / dist;
  // The normal, from the neighbours on the nearer side each way.
  float3 l = posAt(full + float2(-1, 0)), r = posAt(full + float2(1, 0));
  float3 u = posAt(full + float2(0, -1)), dn = posAt(full + float2(0, 1));
  float3 dx = abs(r.z - P.z) < abs(P.z - l.z) ? r - P : P - l;
  float3 dy = abs(dn.z - P.z) < abs(P.z - u.z) ? dn - P : P - u;
  float3 N = normalize(cross(dx, dy));
  if (dot(N, V) < 0.0) N = -N;

  float radiusPx = min(b.x * b.w / P.z, 128.0);
  if (radiusPx < 2.0) return float4(1, dist, 0, 1);
  uint2 q = id & 3;
  // A 4 x 4 pattern of slice angles (a shuffled order, so neighbours differ).
  static const float kOrder[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
  float turn = (kOrder[q.y * 4 + q.x] + 0.5) / 16.0;
  float jitter = frac(52.9829189 * frac(dot(float2(id), float2(0.06711056, 0.00583715))));
  float falloffRange = 0.615 * b.x;
  float falloffMul = -1.0 / falloffRange, falloffAdd = (b.x - falloffRange) / falloffRange + 1.0;

  const int kSlices = 2, kSteps = 5;
  float vis = 0.0;
  [unroll] for (int s = 0; s < kSlices; s++) {
    float phi = (float(s) + turn) * PI / float(kSlices);
    float2 omega = float2(cos(phi), -sin(phi));  // on screen, y down
    float3 dirV = float3(cos(phi), sin(phi), 0.0);
    float3 ortho = dirV - dot(dirV, V) * V;
    float3 axis = normalize(cross(dirV, V));
    float3 projN = N - axis * dot(N, axis);
    float projLen = length(projN);
    float cosN = saturate(dot(projN, V) / max(projLen, 1e-4));
    float n = (dot(ortho, projN) < 0.0 ? -1.0 : 1.0) * acos(cosN);
    float low0 = cos(n + HALF_PI), low1 = cos(n - HALF_PI);
    float h0c = low0, h1c = low1;
    [unroll] for (int k = 0; k < kSteps; k++) {
      float t = (float(k) + jitter) / float(kSteps);
      float2 off = omega * max(t * t * radiusPx, float(k) + 1.0);
      float3 d0 = posAt(full + off) - P, d1 = posAt(full - off) - P;
      float l0 = max(length(d0), 1e-4), l1 = max(length(d1), 1e-4);
      float c0 = lerp(low0, dot(d0 / l0, V), saturate(l0 * falloffMul + falloffAdd));
      float c1 = lerp(low1, dot(d1 / l1, V), saturate(l1 * falloffMul + falloffAdd));
      h0c = max(h0c, c0);
      h1c = max(h1c, c1);
    }
    float h0 = -acos(clamp(h1c, -1.0, 1.0)), h1 = acos(clamp(h0c, -1.0, 1.0));
    h0 = n + clamp(h0 - n, -HALF_PI, HALF_PI);
    h1 = n + clamp(h1 - n, -HALF_PI, HALF_PI);
    float sinN = sin(n);
    float arc0 = (cosN + 2.0 * h0 * sinN - cos(2.0 * h0 - n)) * 0.25;
    float arc1 = (cosN + 2.0 * h1 * sinN - cos(2.0 * h1 - n)) * 0.25;
    vis += projLen * (arc0 + arc1);
  }
  vis /= float(kSlices);
  vis = lerp(vis, 1.0, smoothstep(b.y, b.z, dist));
  return float4(saturate(vis), dist, 0, 1);
}

[numthreads(GROUP, GROUP, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (any(id.xy >= uint2(c.xy))) return;
  out0[id.xy] = occlusion(id.xy);
}

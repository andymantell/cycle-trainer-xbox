#include "geo_cull.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "view.h"

int gGeoCull = kCullAll;

int geoCullFrom(const char* text) {
  if (!std::strcmp(text, "off")) return 0;
  if (text[0] >= '0' && text[0] <= '9') return std::atoi(text) & kCullAll;
  return kCullAll;
}

CullBall ballRound(const uint8_t* points, size_t stride, const uint32_t* index, size_t n) {
  CullBall b;
  if (n == 0) return b;
  auto at = [&](size_t i) {
    Vector3 p;
    std::memcpy(&p, points + size_t(index ? index[i] : i) * stride, sizeof p);
    return p;
  };
  Vector3 lo = at(0), hi = lo;
  for (size_t i = 1; i < n; i++) lo = Vector3Min(lo, at(i)), hi = Vector3Max(hi, at(i));
  b.c = Vector3Scale(Vector3Add(lo, hi), 0.5f);
  float r2 = 0;
  for (size_t i = 0; i < n; i++) r2 = std::max(r2, Vector3DistanceSqr(at(i), b.c));
  b.r = std::sqrt(r2);
  return b;
}

std::vector<CullBall> clusterBalls(const uint8_t* points, size_t stride, const uint32_t* index, size_t n) {
  std::vector<CullBall> out;
  out.reserve((n + kClusterCorners - 1) / kClusterCorners);
  for (size_t i = 0; i < n; i += kClusterCorners)
    out.push_back(ballRound(points, stride, index + i, std::min(n - i, size_t(kClusterCorners))));
  return out;
}

namespace {
// w + s * row (0 x, 1 y, 2 z) of the clip position, as a plane.
void plane(const Matrix& m, int row, float s, float out[4]) {
  const float r[3][4] = {{m.m0, m.m4, m.m8, m.m12}, {m.m1, m.m5, m.m9, m.m13}, {m.m2, m.m6, m.m10, m.m14}};
  const float w[4] = {m.m3, m.m7, m.m11, m.m15};
  for (int i = 0; i < 4; i++) out[i] = w[i] + s * r[row][i];
  const float len = std::max(std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]), 1e-9f);
  for (int i = 0; i < 4; i++) out[i] /= len;
}
Vector3 ahead(const Camera3D& c) { return Vector3Normalize(Vector3Subtract(c.target, c.position)); }
}  // namespace

CullView cullViewOf(const Matrix& viewProj, Vector3 eye, float reach) {
  CullView v;
  for (int i = 0; i < 4; i++) plane(viewProj, i / 2, i % 2 ? -1.0f : 1.0f, v.side[i]);
  v.eye[0] = eye.x, v.eye[1] = eye.y, v.eye[2] = eye.z, v.eye[3] = reach;
  // (world.hlsli swayedAt: 0.22 m each way in x and z, and 0.45 of the wake's
  // push, up to a metre or so, and some of it down.)
  v.look[1] = 0.32f, v.look[2] = 1.0f;
  return v;
}

CullView cullViewShadow(const Matrix& mapViewProj, const Camera3D& cam, float aspect, float nearPlane, Vector3 sun, float texel, float reach) {
  CullView v = cullViewOf(mapViewProj, cam.position, reach);
  if (gGeoCull & kCullTiny) v.look[0] = texel * 0.5f;
  if (!(gGeoCull & kCullUnseen) || cam.projection != CAMERA_PERSPECTIVE) return v;
  Camera3D wide = cam;
  wide.position = Vector3Subtract(cam.position, Vector3Scale(ahead(cam), kSeenBack));
  wide.fovy = std::min(cam.fovy + kSeenWider, 160.0f);
  const Matrix m = viewProjOf(wide, aspect, nearPlane, 20000.0);
  for (int i = 0; i < 5; i++) plane(m, i / 2, i % 2 ? -1.0f : 1.0f, v.seen[i]);
  v.sun[0] = sun.x, v.sun[1] = sun.y, v.sun[2] = sun.z, v.sun[3] = kSeenSweep;
  return v;
}

bool seenOutgrown(const Camera3D& a, const Camera3D& b) {
  return Vector3Distance(a.position, b.position) > kSeenMove || std::fabs(a.fovy - b.fovy) > 1 ||
         Vector3DotProduct(ahead(a), ahead(b)) < std::cos(kSeenTurn * DEG2RAD);
}

bool ballKept(const CullView& v, Vector3 c, float r) {
  auto off = [&](const float p[4]) { return p[0] * c.x + p[1] * c.y + p[2] * c.z + p[3]; };
  for (auto& p : v.side)
    if (off(p) < -r) return false;
  if (v.sun[3] > 0)
    for (auto& p : v.seen) {
      // Its shadow runs from it away from the sun: outside this side all the way?
      const float toSun = p[0] * v.sun[0] + p[1] * v.sun[1] + p[2] * v.sun[2];
      if (off(p) + std::max(0.0f, -toSun * v.sun[3]) < -r) return false;
    }
  return true;
}

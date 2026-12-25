#include "geo_cull.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "leaf_sprays.h"
#include "view.h"
#include "wind.h"

int gGeoCull = kCullOn;

int geoCullFrom(const char* text) {
  if (!std::strcmp(text, "off")) return 0;
  if (text[0] >= '0' && text[0] <= '9') return std::atoi(text) & kCullAll;
  return kCullOn;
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
  // (world.hlsli swayedAt: with the one wind as far as kSwayMost, else 0.22 m
  // each way in x and z; and 0.45 of the wake's push, up to a metre or so,
  // and some of it down.)
  v.look[1] = gOneWind ? kSwayMost : 0.32f, v.look[2] = v.look[1] + 0.68f;
  // (And the leaves of the trees close by turning on their twigs.)
  if (gOneWind && gLeafFlutter) v.look[2] += kFlutterMost;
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

void cullHidden(CullView& v, const Matrix& m) {
  const float x[4] = {m.m0, m.m4, m.m8, m.m12}, y[4] = {m.m1, m.m5, m.m9, m.m13}, z[4] = {m.m2, m.m6, m.m10, m.m14}, w[4] = {m.m3, m.m7, m.m11, m.m15};
  std::memcpy(v.clip[0], x, sizeof x), std::memcpy(v.clip[1], y, sizeof y), std::memcpy(v.clip[2], w, sizeof w);
  // (A perspective's clip z is a line in its w.)
  const float ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  if (ww < 1e-9f) return;  // (a level view: not asked)
  v.zOf[0] = (z[0] * w[0] + z[1] * w[1] + z[2] * w[2]) / ww;
  v.zOf[1] = z[3] - v.zOf[0] * w[3];
  v.look[3] = 1;
}

std::vector<float> depthPyramid(const std::vector<float>& depth, int w, int h) {
  std::vector<float> p(size_t(kPyramidTexW * kPyramidTexH), 1.0f);
  auto at = [&](int l, int x, int y) -> float& { return p[size_t((kPyramidAt[l][1] + y) * kPyramidTexW + kPyramidAt[l][0] + x)]; };
  for (int y = 0; y < kPyramidH; y++)
    for (int x = 0; x < kPyramidW; x++) {
      float far0 = 0;
      for (int j = y * h / kPyramidH; j < ((y + 1) * h + kPyramidH - 1) / kPyramidH; j++)
        for (int i = x * w / kPyramidW; i < ((x + 1) * w + kPyramidW - 1) / kPyramidW; i++) far0 = std::max(far0, depth[size_t(j * w + i)]);
      at(0, x, y) = far0;
    }
  for (int l = 1; l < kPyramidLevels; l++)
    for (int y = 0; y < kPyramidH >> l; y++)
      for (int x = 0; x < kPyramidW >> l; x++)
        at(l, x, y) = std::max({at(l - 1, 2 * x, 2 * y), at(l - 1, 2 * x + 1, 2 * y), at(l - 1, 2 * x, 2 * y + 1), at(l - 1, 2 * x + 1, 2 * y + 1)});
  return p;
}

bool ballHidden(const CullView& v, const std::vector<float>& pyramid, Vector3 c, float r) {
  if (v.look[3] <= 0) return false;
  float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f}, near0 = 1e9f;
  for (int k = 0; k < 8; k++) {  // the corners of the box round it
    const float q[4] = {c.x + (k & 1 ? r : -r), c.y + (k & 2 ? r : -r), c.z + (k & 4 ? r : -r), 1};
    float p[3] = {};
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 4; j++) p[i] += v.clip[i][j] * q[j];
    if (p[2] < 0.2f) return false;
    near0 = std::min(near0, p[2]);
    const float at[2] = {(p[0] / p[2] * 0.5f + 0.5f) * kPyramidW, (0.5f - p[1] / p[2] * 0.5f) * kPyramidH};
    for (int i = 0; i < 2; i++) lo[i] = std::min(lo[i], at[i]), hi[i] = std::max(hi[i], at[i]);
  }
  // (A cell more all round: the antialiasing's jitter.)
  lo[0] = std::max(lo[0] - 1, 0.0f), lo[1] = std::max(lo[1] - 1, 0.0f);
  hi[0] = std::min(hi[0] + 1, kPyramidW - 0.5f), hi[1] = std::min(hi[1] + 1, kPyramidH - 0.5f);
  const float size = std::max(hi[0] - lo[0], hi[1] - lo[1]);
  int l = 0;
  while (size > float(3 << l)) l++;
  if (l >= kPyramidLevels) return false;  // (it fills much of the picture)
  float far0 = 0;
  for (int y = int(lo[1]) >> l; y <= int(hi[1]) >> l; y++)
    for (int x = int(lo[0]) >> l; x <= int(hi[0]) >> l; x++) far0 = std::max(far0, pyramid[size_t((kPyramidAt[l][1] + y) * kPyramidTexW + kPyramidAt[l][0] + x)]);
  // (A thousandth nearer: a depth's own rounding far off.)
  return v.zOf[0] + v.zOf[1] / (near0 * 0.999f) > far0;
}

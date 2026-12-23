#include "cascades.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>

Cascades cascadesFor(const Camera3D& cam, float aspect, float nearPlane, Vector3 dir, Vector3 centre, float extent,
                     int size, const float* keep, Vector3* anchor) {
  Cascades out;
  auto fit = [&](int i, Vector3 c, float radius) {
    const float span = 2 * radius;
    const float texel = span / float(size);
    const float back = std::max(700.0f, radius * 2.4f);
    // Snap the centre to the map's texel grid, in the sun's own frame.
    Camera3D sun{};
    sun.target = {0, 0, 0};
    sun.position = Vector3Scale(dir, back);
    sun.up = {0, 1, 0};
    Matrix basis = viewMatrix(sun);
    Vector3 right{basis.m0, basis.m4, basis.m8}, up{basis.m1, basis.m5, basis.m9};
    const Vector3 from = anchor ? Vector3Subtract(c, anchor[i]) : c;
    float x = Vector3DotProduct(from, right), y = Vector3DotProduct(from, up);
    c = Vector3Add(c, Vector3Add(Vector3Scale(right, std::round(x / texel) * texel - x),
                                 Vector3Scale(up, std::round(y / texel) * texel - y)));
    if (anchor) anchor[i] = c;
    sun.target = c;
    sun.position = Vector3Add(c, Vector3Scale(dir, back));
    sun.fovy = span;
    sun.projection = CAMERA_ORTHOGRAPHIC;
    const double depthFar = back * 2.2;
    out.viewProj[i] = MatrixMultiply(viewMatrix(sun), projectionMatrix(sun, 1, 1, depthFar));
    out.biasUnit[i] = float(1.0 / depthFar);
    out.texel[i] = texel;
  };
  fit(kCascades - 1, centre, extent / 2);

  const bool perspective = cam.projection != CAMERA_ORTHOGRAPHIC;
  const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
  const Vector3 side = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
  const Vector3 up = Vector3CrossProduct(side, fwd);
  const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * aspect;
  const float focus = Vector3Distance(cam.position, cam.target);
  // The near slice takes in the rider and a good way round them.
  const float d0 = focus * 1.5f + 15.0f, d1 = d0 * 4.0f;
  const float bounds[3] = {std::max(nearPlane, 0.1f), d0, d1};
  for (int i = 0; i + 1 < kCascades; i++) {
    out.viewProj[i] = out.viewProj[kCascades - 1];
    if (!perspective) continue;
    Vector3 lo = Vector3Add(cam.position, Vector3Scale(fwd, bounds[i]));
    Vector3 hi = Vector3Add(cam.position, Vector3Scale(fwd, bounds[i + 1]));
    // The slice's centre on the view axis, and its farthest corner from there.
    Vector3 mid = Vector3Scale(Vector3Add(lo, hi), 0.5f);
    float radius = 0;
    for (float d : {bounds[i], bounds[i + 1]})
      for (float sx : {-1.0f, 1.0f})
        for (float sy : {-1.0f, 1.0f}) {
          Vector3 p = Vector3Add(cam.position, Vector3Scale(fwd, d));
          p = Vector3Add(p, Vector3Add(Vector3Scale(side, sx * d * tanX), Vector3Scale(up, sy * d * tanY)));
          radius = std::max(radius, Vector3Distance(p, mid));
        }
    out.centre[i] = mid, out.tight[i] = radius;
    if (keep) {
      const float was = keep[i];
      radius = was > 0 && radius <= was && radius >= was * 0.8f ? was : std::ceil(radius * 1.1f + 1.0f);
    } else {
      radius = std::ceil(radius + 1.0f);  // in whole metres, so the map's scale holds still
    }
    out.radius[i] = radius;
    if (radius * 2 >= extent * 0.8f) continue;
    fit(i, mid, radius);
  }
  return out;
}

#include "scene.h"

Matrix viewMatrix(const Camera3D& cam) { return MatrixLookAt(cam.position, cam.target, cam.up); }

Matrix projectionMatrix(const Camera3D& cam, float aspect, double nearPlane, double farPlane) {
  if (cam.projection == CAMERA_ORTHOGRAPHIC) {
    double top = cam.fovy / 2.0, right = top * aspect;
    return MatrixOrtho(-right, right, -top, top, nearPlane, farPlane);
  }
  return MatrixPerspective(cam.fovy * DEG2RAD, aspect, nearPlane, farPlane);
}

Vector2 worldToScreen(Vector3 p, const Camera3D& cam, int w, int h, double nearPlane, double farPlane) {
  Matrix vp = MatrixMultiply(viewMatrix(cam), projectionMatrix(cam, float(w) / float(h), nearPlane, farPlane));
  Quaternion q = QuaternionTransform(Quaternion{p.x, p.y, p.z, 1}, vp);
  Vector3 ndc{q.x / q.w, q.y / q.w, q.z / q.w};
  return {(ndc.x + 1) / 2 * float(w), (1 - ndc.y) / 2 * float(h)};
}

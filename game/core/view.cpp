#include "view.h"

#include <algorithm>
#include <cmath>


Matrix viewProjOf(const Camera3D& cam, float aspect, double nearPlane, double farPlane) {
  Matrix view = MatrixLookAt(cam.position, cam.target, cam.up), proj;
  if (cam.projection == CAMERA_ORTHOGRAPHIC) {
    double top = cam.fovy / 2.0, right = top * aspect;
    proj = MatrixOrtho(-right, right, -top, top, nearPlane, farPlane);
  } else {
    proj = MatrixPerspective(cam.fovy * DEG2RAD, aspect, nearPlane, farPlane);
  }
  return MatrixMultiply(view, proj);
}

float distanceTo(const BoundingBox& b, Vector3 p) {
  Vector3 q{std::clamp(p.x, b.min.x, b.max.x), std::clamp(p.y, b.min.y, b.max.y), std::clamp(p.z, b.min.z, b.max.z)};
  return Vector3Distance(p, q);
}

const Mesh* tileMesh(const Tile& t, const TileView& v, bool scenery) {
  Vector3 c = Vector3Scale(Vector3Add(t.box.min, t.box.max), 0.5f);
  float half = std::max(t.box.max.x - t.box.min.x, t.box.max.z - t.box.min.z) / 2;
  if (Vector2Distance({c.x, c.z}, {v.target.x, v.target.z}) >= v.viewRadius + half) return nullptr;
  if (v.shadow && scenery && !boxInView(t.box, v.camViewProj, kShadowReach)) return nullptr;
  // The pad is for what the wind sways and for the edge of the shadow blur.
  if (!boxInView(t.box, v.viewProj, 2.0f)) return nullptr;
  float d = distanceTo(t.box, v.eye);
  if (scenery && d > v.sceneryReach) return nullptr;
  bool close = v.forceNear || (!v.forceFar && d < v.lodDistance);
  // Shadows: full detail only near the eye. Further off, only the far map
  // (the whole block, a texel a metre or so across) sees the scenery, and
  // the stand-ins' shapes cast the same shadow at that size for a fraction
  // of the triangles.
  if (v.shadow && scenery && !v.forceNear && d > v.shadowDetail) close = false;
  if (v.shadow && scenery && !close && d > v.farShadow) return nullptr;
  return t.pick(close);
}

TilePick tilePick(const Tile& t, const TileView& v, bool scenery) {
  TilePick out;
  if (v.lodBand <= 0 || !t.lod || v.forceNear || v.forceFar) {
    if (const Mesh* m = tileMesh(t, v, scenery)) {
      (m == &t.mesh ? out.full : out.stand) = m;
      out.dist = distanceTo(t.box, v.eye);
    }
    return out;
  }
  Vector3 c = Vector3Scale(Vector3Add(t.box.min, t.box.max), 0.5f);
  float half = std::max(t.box.max.x - t.box.min.x, t.box.max.z - t.box.min.z) / 2;
  if (Vector2Distance({c.x, c.z}, {v.target.x, v.target.z}) >= v.viewRadius + half) return out;
  if (v.shadow && scenery && !boxInView(t.box, v.camViewProj, kShadowReach)) return out;
  if (!boxInView(t.box, v.viewProj, 2.0f)) return out;
  const float d = distanceTo(t.box, v.eye);
  if (scenery && d > v.sceneryReach) return out;
  out.dist = d;
  // The box's farthest corner: every point of the tile lies between.
  const float fx = std::max(std::fabs(t.box.min.x - v.eye.x), std::fabs(t.box.max.x - v.eye.x));
  const float fy = std::max(std::fabs(t.box.min.y - v.eye.y), std::fabs(t.box.max.y - v.eye.y));
  const float fz = std::max(std::fabs(t.box.min.z - v.eye.z), std::fabs(t.box.max.z - v.eye.z));
  const float dmax = std::sqrt(fx * fx + fy * fy + fz * fz);
  float edge = v.lodDistance;
  if (v.shadow && scenery) edge = std::min(edge, v.shadowDetail);
  const float b = edge * v.lodBand * 0.5f;
  const bool wantNear = d < edge + b && t.mesh.vertexCount;
  bool wantFar = dmax > edge - b || !wantNear;
  if (v.shadow && scenery && d > v.farShadow) wantFar = false;
  if (wantNear) out.full = &t.mesh;
  if (wantFar) out.stand = t.farMesh.vertexCount ? &t.farMesh : t.impMesh.vertexCount ? &t.impMesh : nullptr;
  if (out.full && out.stand) out.edge = edge;
  return out;
}

long drawnVertices(const std::vector<Tile>& tiles, const TileView& v, bool scenery) {
  long n = 0;
  for (auto& t : tiles)
    if (const Mesh* m = tileMesh(t, v, scenery)) n += m->vertexCount + (m == &t.farMesh ? t.impMesh.vertexCount : 0);
  return n;
}

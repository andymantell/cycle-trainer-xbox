#include "stage_draw.h"

#include <algorithm>
#include <cmath>

#include "scenery.h"
#include "terrain.h"

long gDrawn[2] = {0, 0};

BlockView blockOf(const Stage& st) {
  const Terrain& t = *st.terrain;
  return {{(t.minX + t.maxX) / 2, (t.baseY + t.peakY) / 2, (t.minZ + t.maxZ) / 2},
          std::max(t.maxX - t.minX, t.maxZ - t.minZ)};
}

void drawStage(Stage& st, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj,
               const Camera3D& cam, float viewRadius, float clock, const Rider* rider, const Ride* ride, Matrix bike,
               const std::string& lod, const ViewTuning& tune, const GhostDraw& ghost) {
  // A tile is drawn if it is near enough and some of it is inside this
  // pass's view (the camera's, or the box the sun's shadow map covers);
  // close to the camera in full, further off as its far stand-ins.
  TileView v;
  v.viewProj = viewProj;
  v.camViewProj = camViewProj;
  v.shadow = pass == Pass::Shadow;
  v.target = cam.target;
  v.viewRadius = viewRadius;
  v.eye = cam.position;
  v.lodDistance = tune.lodDistance;
  v.sceneryReach = tune.sceneryReach;
  v.farShadow = tune.farShadow;
  v.forceFar = lod == "far";
  v.forceNear = lod == "near";
  const Matrix id = MatrixIdentity();
  auto draw = [&](const std::vector<Tile>& tiles, bool scenery) {
    for (auto& tile : tiles)
      if (const Mesh* m = tileMesh(tile, v, scenery)) {
        gDrawn[pass == Pass::Scene] += m->triangleCount;
        out.draw(*m, id);
      }
  };
  // Land built smooth brings its own normals; the shader is told while it draws.
  const bool smoothLand = pass == Pass::Scene && st.terrain->smooth;
  if (smoothLand) out.setSmooth(true);
  draw(st.terrain->tiles, false);
  if (pass == Pass::Scene) {
    // The land out to the horizon: only in view of the camera (no shadows
    // out there), however far away.
    for (auto& tile : st.terrain->skirt)
      if (boxInView(tile.box, v.viewProj, 2.0f)) {
        gDrawn[1] += tile.mesh.triangleCount;
        out.draw(tile.mesh, id);
      }
  }
  if (smoothLand) out.setSmooth(false);
  draw(st.scenery.tiles, true);
  if (pass == Pass::Scene) {
    out.setWater(!st.terrain->frozen);  // ice doesn't ripple
    out.draw(st.terrain->water, id);
    out.setWater(false);
  }
  const Terrain& t = *st.terrain;
  for (auto& cl : st.scenery.cloudList) {
    if (!tune.meshClouds) break;
    float span = t.maxX - t.minX;
    float x = t.minX + std::fmod(cl.pos.x - t.minX + clock * cl.speed + span * 10, span);
    Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(cl.scale, cl.scale * 0.8f, cl.scale), MatrixRotateY(cl.yaw)),
                              MatrixTranslate(x, cl.pos.y, cl.pos.z));
    out.draw(st.scenery.clouds[cl.kind], m);
  }
  auto drawPart = [&](const Mesh& mesh, Matrix model) { out.draw(mesh, model); };
  // First person: the rider's shadow on the road, but not the rider (the
  // camera is in their head).
  if (rider && ride && (pass == Pass::Shadow || tune.drawRider)) rider->draw(drawPart, bike, *ride);
  // The ghost last, see-through over everything else, and casting no shadow.
  if (ghost.on && ghost.rider && pass == Pass::Scene) {
    out.setGhost(0.42f);
    ghost.rider->draw(drawPart, ghost.bike, ghost.ride);
    out.setGhost(0);
  }
}

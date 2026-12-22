// Drawing a stage for one of the renderer's passes: the land and scenery
// tiles in view at the detail their distance calls for, the horizon,
// water, clouds, the rider and the ghost. From cycle-trainer's
// stage_draw.cpp, with DrawMesh and rlgl's matrices swapped for a SceneSink
// and the pass's view-projection.
#pragma once
#include <string>
#include <vector>

#include "ride.h"
#include "rider.h"
#include "scene.h"
#include "stage.h"
#include "view.h"

struct BlockView {
  Vector3 centre;
  float size;
};
// The middle of a stage's block of land, and how wide it is.
BlockView blockOf(const Stage& st);

// What the camera changes about what a frame draws.
struct ViewTuning {
  float lodDistance = kLodDistance, sceneryReach = 1e9f, farShadow = kFarShadowDistance;
  // And in the near shadow maps: beyond it a tile casts its far layer's
  // shadow (a tree: its impostor turned to the sun, its outline in a few
  // triangles in place of every leaf card).
  float nearMapDetail = kShadowDetail;
  float farMapDetail = kFarMapDetail;  // full-detail shadows this close in the far shadow map (SceneSink::farShadowMap)
  bool drawRider = true;
  // The low-poly clouds (scenery's cloudList). Off by default: the
  // renderer's sky draws its own; on for renderers that don't.
  bool meshClouds = false;
  // The GPU probe's (gpu_probe.h): what to leave out, to time a frame without it.
  bool shadowLand = true, shadowScenery = true, sceneLand = true, sceneScenery = true, grass = true, flowers = true, riderShadow = true;
  bool detail = true;  // the small things on the ground (detail.h)
  bool trees = true;   // the instanced trees (Scenery::treeLayer)
  bool farGroups = true;  // far scenery merged by blocks where a whole block is far (FarGroups); false: tile by tile
  // Levels of detail cross-fade across a band round each switch (kLodBand,
  // SceneSink::setLodFade); false: hard switches, as before (--lod-fade off).
  bool lodFade = true;
};

// Triangles sent to the GPU, per pass, since the last reset (for --bench).
extern long gDrawn[2];
// The same, by what they are: [pass][kind], the pass 0 shadow, 1 scene.
enum DrawnKind { kDrawnLand, kDrawnScenery, kDrawnStandIn, kDrawnOther, kDrawnKinds };
extern long long gDrawnBy[2][kDrawnKinds];
// "shadow: land 0.10M, scenery 0.52M, stand-ins 0.05M, rider etc 0.01M;
// scene: ..." (millions of triangles since the last call), and resets the
// counts: call it once a frame.
std::string drawnByLine();

// The ghost rider, when there's one to draw this frame.
struct GhostDraw {
  bool on = false;
  const Rider* rider = nullptr;
  Ride ride;
  Matrix bike = MatrixIdentity();
};

// viewProj: this pass's (the camera's, or the sun's); camViewProj: the
// camera's, for the shadow pass's reach test.
void drawStage(Stage& st, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj,
               const Camera3D& cam, float viewRadius, float clock, const Rider* rider, const Ride* ride, Matrix bike,
               const std::string& lod, const ViewTuning& tune, const GhostDraw& ghost);

// What the rider's own shadow map draws, gathered to find where it goes:
// the rider and, with them, the animals near the camera (StageDemo::draw).
// The map is a small box, so it must sit on the rider alone. (It sat on
// the middle of everything gathered: a few cows or birds tens of metres
// off pulled it away and the rider's shadow went, until they were passed.)
class RiderCast : public SceneSink {
 public:
  struct Part {
    const Mesh* mesh;
    Matrix model;
    bool rider;
  };
  std::vector<Part> parts;
  RiderCast() { castWorld = false; }
  void draw(const Mesh& mesh, const Matrix& model) override;
  void setWater(bool) override {}
  void setSmooth(bool) override {}
  void setGhost(float) override {}
  void setRider(bool on) override { rider_ = on; }
  // The middle of a box `radius` metres each way seen from the sun (sun:
  // the way to it, unit), on the rider (on all there is, with no rider);
  // and drops the animals that would fall outside it.
  Vector3 aim(Vector3 sun, float radius);

 private:
  bool rider_ = false;
};

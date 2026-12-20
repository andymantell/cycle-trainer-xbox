// What a frame draws of a stage: tiles out of reach of the camera or out
// of the pass's view are skipped, and tiles far from the camera draw their
// far stand-ins. Plain maths, no GL, so the stats tool and the tests count
// exactly what the game would draw.
#pragma once
#include <vector>

#include "meshes.h"
#include "rl.h"

// What stands on the land throws short shadows (the land itself can throw
// long ones), so in the shadow pass a scenery tile is only worth drawing
// if it is within a shadow's length of what the camera sees.
constexpr float kShadowReach = 20;
constexpr float kShadowDetail = 200;  // scenery casts its full-detail shadow this close to the eye; stand-ins beyond
// The same in the far (whole-block) shadow map while the near map is in
// use: the far map is only read past the near map's square (40-60 m off
// in the chase view), so leaf-by-leaf shadows further out cost the most
// (dense woods: half the far map's triangles, each leaf card alpha
// tested) for the least. Rainforest, Scenery tour 0.1.378: 5 ms of shadow.
constexpr float kFarMapDetail = 60;

// Seen from further off than this, scenery throws no shadow: a tree's
// shadow is then a texel or two of a shadow map spread over the whole
// block, and the overview looks the same without them (checked in
// screenshots), for half the cost of drawing the far layer.
constexpr float kFarShadowDistance = 1600;

// Levels of detail cross-fade (SceneSink::setLodFade) over a band this
// share of the switch's distance wide, centred on it: full-detail scenery
// at 150 m dissolves into its stand-ins between 141 and 159 m. Both levels
// are drawn across the band, so wider costs more.
constexpr float kLodBand = 0.12f;

struct TileView {
  Matrix viewProj{};     // this pass's: the camera's, or the sun's for the shadow map
  Matrix camViewProj{};  // the camera's, for the shadow pass's reach test
  bool shadow = false;
  Vector3 target{};      // tiles further than viewRadius from it (in x and z) are skipped
  float viewRadius = 1e9f;
  Vector3 eye{};         // the camera: level of detail is measured from it in both passes
  float lodDistance = kLodDistance;
  float sceneryReach = 1e9f;  // scenery further than this from the eye is skipped (the land never is)
  float farShadow = kFarShadowDistance;  // far scenery past this casts no shadow (the render quality sets it)
  bool forceFar = false, forceNear = false;  // --lod far / near, to compare
  float shadowDetail = kShadowDetail;  // the shadow pass: full detail this close to the eye (kShadowDetail, kFarMapDetail)
  float lodBand = 0;  // kLodBand to cross-fade the levels (tilePick); 0: a hard switch, as before
};

// The view-projection BeginMode3D sets up for this camera, with the clip
// planes the renderer uses.
Matrix viewProjOf(const Camera3D& cam, float aspect, double nearPlane = 1.0, double farPlane = 20000.0);

// Distance from p to the nearest point of the box.
float distanceTo(const BoundingBox& b, Vector3 p);

// The mesh to draw for a tile in this view, or null. scenery: a tile that
// stands on the land (the shadow pass keeps only those near the view).
const Mesh* tileMesh(const Tile& t, const TileView& v, bool scenery);

// The same with the levels cross-fading (TileView::lodBand): across the
// band round `edge` both the full detail (fading out) and the far layer
// (fading in) are drawn. edge 0: whichever is drawn is drawn whole.
struct TilePick {
  const Mesh* full = nullptr;  // full detail
  const Mesh* stand = nullptr;  // the far layer (Tile::farMesh, else impMesh; the impostors go with farMesh)
  float edge = 0;
  float dist = 0;  // the tile's nearest point from the eye
};
TilePick tilePick(const Tile& t, const TileView& v, bool scenery);

// How many vertices a pass would draw from these tiles.
long drawnVertices(const std::vector<Tile>& tiles, const TileView& v, bool scenery);

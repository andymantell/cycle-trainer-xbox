#include "stage_draw.h"

#include "lighting.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "scenery.h"
#include "terrain.h"

long gDrawn[2] = {0, 0};
long long gDrawnBy[2][kDrawnKinds] = {};

std::string drawnByLine() {
  char b[200];
  auto m = [](long long n) { return double(n) / 1e6; };
  std::snprintf(b, sizeof b,
                "Triangles, shadow: land %.2fM, scenery %.2fM, stand-ins %.2fM, rider etc %.2fM; scene: land %.2fM, scenery %.2fM, "
                "stand-ins %.2fM, rider etc %.2fM",
                m(gDrawnBy[0][0]), m(gDrawnBy[0][1]), m(gDrawnBy[0][2]), m(gDrawnBy[0][3]), m(gDrawnBy[1][0]),
                m(gDrawnBy[1][1]), m(gDrawnBy[1][2]), m(gDrawnBy[1][3]));
  for (auto& pass : gDrawnBy)
    for (auto& n : pass) n = 0;
  return b;
}

namespace {
// Counts what a pass's sink is sent: the tiles by their layer, the rest
// (rider, ghost, clouds) as other.
struct Counting : SceneSink {
 public:
  SceneSink& to;
  int pass;
  int kind = kDrawnOther;
  Counting(SceneSink& t, int p) : to(t), pass(p) {}
  void draw(const Mesh& m, const Matrix& model) override {
    gDrawnBy[pass][kind] += m.triangleCount;
    to.draw(m, model);
  }
  void setWater(bool on) override { to.setWater(on); }
  void setSmooth(bool on) override { to.setSmooth(on); }
  void setGhost(float a) override { to.setGhost(a); }
  void setImpostor(bool on) override { to.setImpostor(on); }
  void setSolid(bool on) override { to.setSolid(on); }
  void setRider(bool on) override { to.setRider(on); }
  void setLodFade(float in, float out, float band) override { to.setLodFade(in, out, band); }
  void drawGrass(const Mesh& clump, const Mesh& inst, int count) override {
    gDrawnBy[pass][kDrawnScenery] += (long long)clump.vertexCount / 3 * (count >= 0 ? std::min(count, inst.vertexCount) : inst.vertexCount);
    to.drawGrass(clump, inst, count);
  }
  // (Not counted: only the graphics card knows how many it drew.)
  bool drawSward(const Mesh* levels, int n, const Mesh& inst, int count, float dist) override {
    return to.drawSward(levels, n, inst, count, dist);
  }
  void drawDetail(const Mesh& model, const Mesh& inst, int first, int count) override {
    gDrawnBy[pass][kDrawnScenery] += (long long)model.triangleCount * count;
    to.drawDetail(model, inst, first, count);
  }
  // (What the GPU draws of a model in patches only the renderer hears of.)
  bool takesPatches() const override { return to.takesPatches(); }
  void drawPatches(const Mesh& model, const Mesh& inst, int first, int count, const Vector4* at) override { to.drawPatches(model, inst, first, count, at); }
  void setDetailPrepass(bool on) override { to.setDetailPrepass(on); }
};
}

BlockView blockOf(const Stage& st) {
  const Terrain& t = *st.terrain;
  return {{(t.minX + t.maxX) / 2, (t.baseY + t.peakY) / 2, (t.minZ + t.maxZ) / 2},
          std::max(t.maxX - t.minX, t.maxZ - t.minZ)};
}

void drawStage(Stage& st, SceneSink& sink, Pass pass, const Matrix& viewProj, const Matrix& camViewProj,
               const Camera3D& cam, float viewRadius, float clock, const Rider* rider, const Ride* ride, Matrix bike,
               const std::string& lod, const ViewTuning& tune, const GhostDraw& ghost) {
  if (sink.groundOnly) {
    // (The land in full, however far: it has the one level.)
    const Matrix here = MatrixIdentity();
    sink.setSmooth(st.terrain->smooth);
    for (const std::vector<Tile>* tiles : {&st.terrain->tiles, &st.terrain->skirt, &st.scenery.groundTiles}) {
      if (tiles == &st.scenery.groundTiles) sink.setSmooth(false);  // (it brings its own normals)
      for (const Tile& tile : *tiles)
        if (tile.mesh.vertexCount && boxInView(tile.box, viewProj)) sink.draw(tile.mesh, here);
    }
    return;
  }
  // A tile is drawn if it is near enough and some of it is inside this
  // pass's view (the camera's, or the box the sun's shadow map covers);
  // close to the camera in full, further off as its far stand-ins.
  Counting out(sink, pass == Pass::Scene);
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
  if (v.shadow) v.shadowDetail = sink.farShadowMap ? tune.farMapDetail : tune.nearMapDetail;
  v.forceFar = lod == "far";
  v.forceNear = lod == "near";
  const int parts = tune.lodFade ? gLodFadeParts : 0;
  // (Not in the shadow maps with gShadowSteady: there a tile across the band
  // drew its stand-ins too, over the same trees and houses in full, for the
  // pixel shader to cut away: work that a soft shadow doesn't show.)
  v.lodBand = parts & (pass == Pass::Scene ? kFadeTiles : gShadowSteady ? 0 : kFadeShadows) ? kLodBand : 0.0f;
  const float band = tune.lodFade ? kLodBand : 0.0f;  // (the instanced things')
  const float bandHalf = v.lodDistance * v.lodBand * 0.5f;  // (the scene's full-detail edge's)
  const Matrix id = MatrixIdentity();
  // Nearest first, so what's hidden behind near trees fails the depth
  // test before any shading (the hardware's coarse depth rejects whole
  // blocks of pixels at once). The scene pass only: the shadow maps
  // look from the sun.
  struct Pick {
    float dist;
    const Tile* tile;
    const Mesh* m;
    float fadeIn = 0, fadeOut = 0;  // its cross-fade's edges (SceneSink::setLodFade)
  };
  std::vector<Pick> order;
  // The scene pass's far groups (FarGroups): a block whose every tile is
  // past full detail's distance is drawn merged, its tiles not.
  std::vector<char> groupFar;
  auto draw = [&](const std::vector<Tile>& tiles, bool scenery, const FarGroups* groups = nullptr) {
    order.clear();
    const bool grouped = groups && groups->count() > 0 && pass == Pass::Scene && !v.forceNear && tune.farGroups;
    if (grouped) {
      groupFar.assign(size_t(groups->count()), 1);
      for (auto& tile : tiles)
        if (tile.group >= 0 && tile.group < groups->count() && distanceTo(tile.box, v.eye) < v.lodDistance + bandHalf) groupFar[size_t(tile.group)] = 0;
      for (int g = 0; g < groups->count(); g++)
        if (groupFar[size_t(g)])
          for (int k = groups->first[size_t(g)]; k < groups->first[size_t(g) + 1]; k++) {
            const Tile& part = groups->parts[size_t(k)];
            if (const Mesh* m = tileMesh(part, v, scenery)) order.push_back({distanceTo(part.box, v.eye), &part, m});
          }
    }
    for (auto& tile : tiles) {
      if (grouped && tile.group >= 0 && tile.group < groups->count() && groupFar[size_t(tile.group)]) continue;
      // Across the band round the switch, both levels, each with its share
      // of the pixels (tilePick).
      const TilePick tp = tilePick(tile, v, scenery);
      if (tp.full) order.push_back({tp.dist, &tile, tp.full, 0, tp.edge});
      if (tp.stand) order.push_back({tp.dist, &tile, tp.stand, tp.edge, 0});
    }
    if (pass == Pass::Scene)
      std::sort(order.begin(), order.end(), [](const Pick& a, const Pick& b) { return a.dist < b.dist; });
    for (const Pick& pk : order) {
      const Tile& tile = *pk.tile;
      const Mesh* m = pk.m;
      const bool far = m == &tile.farMesh || m == &tile.impMesh;
      out.kind = !scenery ? kDrawnLand : far ? kDrawnStandIn : kDrawnScenery;
      const bool fading = pk.fadeIn > 0 || pk.fadeOut > 0;
      if (fading) out.setLodFade(pk.fadeIn, pk.fadeOut, v.lodBand);
      if (m != &tile.impMesh) {
        gDrawn[pass == Pass::Scene] += m->triangleCount;
        out.draw(*m, id);
      }
      // The far trees' impostors go with the far layer.
      if (far && tile.impMesh.vertexCount) {
        gDrawn[pass == Pass::Scene] += tile.impMesh.triangleCount;
        out.setImpostor(true);
        out.draw(tile.impMesh, id);
        out.setImpostor(false);
      }
      if (fading) out.setLodFade(0, 0, 0);
    }
    out.kind = kDrawnOther;
  };
  // Land built smooth brings its own normals; the shader is told while it draws.
  const bool smoothLand = pass == Pass::Scene && st.terrain->smooth;
  // (The GPU probe leaves the land or the scenery out of a pass.)
  const bool still = pass == Pass::Scene || sink.castWorld;
  const bool withLand = still && (pass == Pass::Scene ? tune.sceneLand : tune.shadowLand);
  const bool withScenery = still && (pass == Pass::Scene ? tune.sceneScenery : tune.shadowScenery);
  if (smoothLand) out.setSmooth(true);
  if (pass == Pass::Shadow) out.setSolid(true);  // (no cut-outs in the land)
  if (withLand) draw(st.terrain->tiles, false);
  if (pass == Pass::Shadow) out.setSolid(false);
  if (pass == Pass::Scene && withLand) {
    // The land out to the horizon: only in view of the camera (no shadows
    // out there), however far away.
    for (auto& tile : st.terrain->skirt)
      if (boxInView(tile.box, v.viewProj, 2.0f)) {
        gDrawn[1] += tile.mesh.triangleCount;
        out.kind = kDrawnLand;
        out.draw(tile.mesh, id);
        out.kind = kDrawnOther;
      }
  }
  if (smoothLand) out.setSmooth(false);
  if (withScenery) draw(st.scenery.tiles, true, &st.scenery.farGroups);
  if (pass == Pass::Scene && tune.grass) drawGrass(st.scenery.grass, out, cam.position, camViewProj, tune.flowers);
  // The small things on the ground (detail.h): with the scenery, in both passes.
  // (Its levels cross-fade in the lit pass only: in the shadow maps the
  // levels' outlines hardly differ, and drawing two across each band cost
  // ~0.8 ms of shadow in the autumn woods, Xbox 7f789ee.)
  const float detailBand = pass == Pass::Scene && (parts & kFadeDetail) ? band : 0.0f;
  if (withScenery && tune.detail && sink.castDetail)
    drawDetail(st.scenery.detail, out, pass, cam.position, pass == Pass::Scene ? camViewProj : v.viewProj, 1e9f, true, nullptr, 0.0f, detailBand);
  // The trees drawn instanced (Scenery::treeLayer), out to where their tiles' far layers take over.
  // A square of them is drawn where its tile draws full detail (resident,
  // within the distance for it), so the impostors in the tile's far layer
  // take over exactly where they stop.
  // Not into the far shadow map (gShadowFade): it is read only past the
  // near maps (~90 m and more), where the tiles' far layers, the trees'
  // impostors turned to the sun, cast the same shadow; the instanced trees
  // there drew every tree out to 150 m a second time.
  const bool treesCast = !(pass == Pass::Shadow && sink.farShadowMap && gShadowFade);
  if (withScenery && tune.trees && treesCast && !st.scenery.treeLayer.chunks.empty()) {
    const bool treeFade = (parts & kFadeTreeEdge) && !v.forceNear && !v.forceFar && pass == Pass::Scene;
    const float treeBand = pass == Pass::Scene && (parts & (kFadeTreeEdge | kFadeTreeLevels)) ? band : 0.0f;
    const float treeHalf = treeFade ? v.lodDistance * band * 0.5f : 0.0f;
    const float per = st.scenery.soup.size() / kDetailChunk;  // tree squares to a tile
    auto show = [&](int cx, int cz) {
      if (v.forceNear) return true;
      if (v.forceFar) return false;
      auto it = st.scenery.tileAt.find({int(std::floor(float(cx) / per)), int(std::floor(float(cz) / per))});
      if (it == st.scenery.tileAt.end()) return false;
      for (int i : it->second) {
        const Tile& tl = st.scenery.tiles[size_t(i)];
        if (tl.mesh.vertexCount && distanceTo(tl.box, v.eye) < v.lodDistance + treeHalf) return true;
      }
      return false;
    };
    out.setDetailPrepass(true);
    // (Out over the band round the switch, fading out as the tile's
    // impostors fade in: drawDetail's lastEdge.)
    drawDetail(st.scenery.treeLayer, out, pass, cam.position, pass == Pass::Scene ? camViewProj : v.viewProj,
               std::min(v.lodDistance + treeHalf, v.sceneryReach), false, show, treeFade ? v.lodDistance : 0.0f, treeBand,
               (parts & kFadeTreeLevels) != 0);
    out.setDetailPrepass(false);
  }
  if (pass == Pass::Scene) {
    out.setWater(!st.terrain->frozen);  // ice doesn't ripple
    out.draw(st.terrain->water, id);
    out.setWater(false);
  }
  const Terrain& t = *st.terrain;
  for (auto& cl : st.scenery.cloudList) {
    if (!tune.meshClouds || !still) break;
    float span = t.maxX - t.minX;
    float x = t.minX + std::fmod(cl.pos.x - t.minX + clock * cl.speed + span * 10, span);
    Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(cl.scale, cl.scale * 0.8f, cl.scale), MatrixRotateY(cl.yaw)),
                              MatrixTranslate(x, cl.pos.y, cl.pos.z));
    out.draw(st.scenery.clouds[cl.kind], m);
  }
  auto drawPart = [&](const Mesh& mesh, Matrix model) { out.draw(mesh, model); };
  // First person: the rider's shadow on the road, but not the rider (the
  // camera is in their head).
  if (rider && ride && (pass == Pass::Shadow ? tune.riderShadow && sink.castRider : tune.drawRider)) {
    out.setRider(true);
    rider->draw(drawPart, bike, *ride);
    out.setRider(false);
  }
  // The ghost last, see-through over everything else, and casting no shadow.
  if (ghost.on && ghost.rider && pass == Pass::Scene) {
    out.setGhost(0.42f);
    ghost.rider->draw(drawPart, ghost.bike, ghost.ride);
    out.setGhost(0);
  }
}

void RiderCast::draw(const Mesh& mesh, const Matrix& model) { parts.push_back({&mesh, model, rider_}); }

Vector3 RiderCast::aim(Vector3 sun, float radius) {
  // How far past the box's side a model's origin can be and still reach in.
  constexpr float kReach = 3;
  bool rider = false;
  for (const Part& p : parts) rider = rider || p.rider;
  Vector3 c{};
  float n = 0;
  for (const Part& p : parts)
    if (p.rider == rider) c = Vector3Add(c, Vector3{p.model.m12, p.model.m13, p.model.m14}), n++;
  if (n > 0) c = Vector3Scale(c, 1 / n);
  // (By how far off the sun's line through the middle: a bird high over
  // the rider still shades them.)
  parts.erase(std::remove_if(parts.begin(), parts.end(),
                             [&](const Part& p) {
                               const Vector3 d = Vector3Subtract({p.model.m12, p.model.m13, p.model.m14}, c);
                               const Vector3 off = Vector3Subtract(d, Vector3Scale(sun, Vector3DotProduct(d, sun)));
                               return !p.rider && Vector3Length(off) > radius * 1.42f + kReach;
                             }),
              parts.end());
  return c;
}

// Level of detail and the GPU budget, without a window: the far stand-ins
// keep each model's shape and colours in fewer triangles; tiles pick full
// detail or stand-ins by distance and skip what's out of view; the budget
// keeps full detail round the road; and real stages stay inside the
// numbers the Dell's HD 4000 was given (see tools/stage_stats.cpp).
#include <chrono>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "biome.h"
#include "camera.h"
#include "graphics.h"
#include "material.h"
#include "profile.h"
#include "stage.h"
#include "view.h"

static int failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    if (!(cond)) {                                       \
      failures++;                                        \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

namespace {

BoundingBox boxOf(const Soup& s) {
  BoundingBox b{{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}};
  for (auto& p : s.pos) b.min = Vector3Min(b.min, p), b.max = Vector3Max(b.max, p);
  return b;
}
std::set<unsigned> coloursOf(const Soup& s) {
  std::set<unsigned> c;
  for (auto& k : s.col) c.insert(unsigned(k.r) << 16 | unsigned(k.g) << 8 | k.b);
  return c;
}
bool inside(const BoundingBox& in, const BoundingBox& out) {
  const float e = 1e-3f;
  return in.min.x >= out.min.x - e && in.min.y >= out.min.y - e && in.min.z >= out.min.z - e &&
         in.max.x <= out.max.x + e && in.max.y <= out.max.y + e && in.max.z <= out.max.z + e;
}

// A tree of sorts: a box trunk, and a crown of many small faces in two greens.
Soup testTree() {
  Soup s;
  Color bark{110, 80, 50, 255}, leafA{60, 140, 60, 255}, leafB{70, 150, 64, 255};
  auto box = [&](Vector3 a, Vector3 b, Color c) {
    Vector3 v[8];
    for (int i = 0; i < 8; i++) v[i] = {(i & 1) ? b.x : a.x, (i & 2) ? b.y : a.y, (i & 4) ? b.z : a.z};
    s.quad(v[0], v[1], v[3], v[2], c), s.quad(v[4], v[6], v[7], v[5], c), s.quad(v[0], v[4], v[5], v[1], c);
    s.quad(v[2], v[3], v[7], v[6], c), s.quad(v[0], v[2], v[6], v[4], c), s.quad(v[1], v[5], v[7], v[3], c);
  };
  box({-0.15f, 0, -0.15f}, {0.15f, 2, 0.15f}, bark);
  for (int i = 0; i < 6; i++)
    for (int j = 0; j < 6; j++) {
      float a = i * PI / 6, b = j * 2 * PI / 6;
      Vector3 p{1.5f * std::sin(a) * std::cos(b), 4 + 1.5f * std::cos(a), 1.5f * std::sin(a) * std::sin(b)};
      box(Vector3Subtract(p, {0.3f, 0.3f, 0.3f}), Vector3Add(p, {0.3f, 0.3f, 0.3f}), (i + j) % 2 ? leafA : leafB);
    }
  return s;
}

void testStandIns() {
  Soup tree = testTree();
  size_t tris = tree.pos.size() / 3;
  Soup simple = simplify(tree, 0.25f), foliage = foliageStandIn(tree);
  CHECK(simple.pos.size() % 3 == 0 && foliage.pos.size() % 3 == 0, "stand-ins are whole triangles");
  CHECK(simple.pos.size() / 3 < tris / 2, "simplify: %zu of %zu triangles", simple.pos.size() / 3, tris);
  CHECK(coloursOf(simple) == coloursOf(tree), "simplify keeps every colour (every piece)");
  CHECK(inside(boxOf(simple), boxOf(tree)), "simplify stays inside the model");
  // The crown (the two greens are one piece) as a double pyramid tapering
  // to the ground; the thin trunk left out.
  CHECK(foliage.pos.size() / 3 == 8, "foliage stand-in: %zu triangles", foliage.pos.size() / 3);
  CHECK(coloursOf(foliage).size() == 1 && !coloursOf(foliage).count(110u << 16 | 80u << 8 | 50u),
        "foliage stand-in: one green, no bark");
  CHECK(inside(boxOf(foliage), boxOf(tree)), "foliage stand-in stays inside the model");
  BoundingBox a = boxOf(foliage), b = boxOf(tree);
  CHECK(std::fabs(a.max.y - b.max.y) < 1e-3f && std::fabs(a.min.y - b.min.y) < 1e-3f, "and is as tall");
  for (auto& c : foliage.col) CHECK(c.a == 255, "stand-ins don't sway");

  // The real models: every stand-in no bigger than its model, inside it.
  preloadParts();
  for (const char* name : {"pine_0", "pine_0_far", "chalet", "vines", "camper", "rock_0", "castle_ruin", "olive_1"}) {
    const Soup &full = part(name), &far = partFar(name), &fol = partFar(name, true);
    CHECK(!far.pos.empty() && far.pos.size() <= full.pos.size(), "%s: far %zu of %zu", name, far.pos.size(), full.pos.size());
    CHECK(fol.pos.size() <= far.pos.size(), "%s: the foliage stand-in is no bigger", name);
    CHECK(inside(boxOf(far), boxOf(full)) && inside(boxOf(fol), boxOf(full)), "%s: stand-ins inside the model", name);
    CHECK(partSize(name) > 0.1f, "%s has a size", name);
  }
  CHECK(partFar("pine_0", true).pos.size() / 3 <= 16, "a pine from far off is a handful of triangles");
}

void testTiles() {
  TiledSoup ts(64, true);
  Soup cube = testTree();
  // Tile (0,0) has full detail and a stand-in; (1,0) full detail only (small things); (2,0) a stand-in only.
  ts.at({10, 0, 10}).append(cube, MatrixIdentity());
  ts.farAt({10, 0, 10}).append(foliageStandIn(cube), MatrixIdentity());
  ts.at({70, 0, 10}).append(cube, MatrixTranslate(70, 0, 10));
  ts.farAt({140, 0, 10}).append(foliageStandIn(cube), MatrixTranslate(140, 0, 10));
  std::vector<Tile> tiles = ts.layout();
  CHECK(tiles.size() == 3, "three tiles");
  CHECK(ts.vertexCount() == ts.nearVertexCount() + ts.farVertexCount(), "counts add up");
  for (auto& t : tiles) CHECK(t.lod, "scenery tiles have a far layer");
  CHECK(tiles[0].pick(true) == &tiles[0].mesh && tiles[0].pick(false) == &tiles[0].farMesh, "close: full; far off: stand-in");
  CHECK(tiles[1].pick(true) == &tiles[1].mesh && tiles[1].pick(false) == nullptr, "small things vanish from far off");
  CHECK(tiles[2].pick(true) == &tiles[2].farMesh && tiles[2].pick(false) == &tiles[2].farMesh, "no full detail: the stand-in");
  CHECK(tiles[0].box.min.y <= 0 && tiles[0].box.max.y >= 5, "the box covers the tile's models");
  Tile land;
  land.mesh.vertexCount = 30;
  CHECK(land.pick(true) == &land.mesh && land.pick(false) == &land.mesh, "the land is the same at every distance");

  // What a view draws: a camera 100 m off looking at tile (0,0).
  Camera3D cam{{30, 60, 100}, {30, 0, 30}, {0, 1, 0}, 18, CAMERA_PERSPECTIVE};
  TileView v;
  v.viewProj = v.camViewProj = viewProjOf(cam, 16.0f / 9.0f);
  v.target = cam.target;
  v.eye = cam.position;
  CHECK(tileMesh(tiles[0], v, true) == &tiles[0].mesh, "in view and close: full detail");
  CHECK(tileMesh(tiles[2], v, true) == nullptr, "out of view: nothing");
  v.lodDistance = 50;
  CHECK(tileMesh(tiles[0], v, true) == &tiles[0].farMesh, "past the LOD distance: the stand-in");
  // Cross-fading (kLodBand): across the band round the switch both levels
  // are drawn, sharing the edge; well inside or past it, one, whole.
  {
    const float d = distanceTo(tiles[0].box, v.eye);
    v.lodBand = kLodBand;
    v.lodDistance = d + 3;  // (the tile's nearest point just inside the band)
    TilePick p = tilePick(tiles[0], v, true);
    CHECK(p.full == &tiles[0].mesh && p.stand == &tiles[0].farMesh && p.edge == v.lodDistance, "in the band: both, sharing the edge");
    v.lodDistance = d * 3;  // (the whole tile well inside)
    p = tilePick(tiles[0], v, true);
    CHECK(p.full == &tiles[0].mesh && !p.stand && p.edge == 0, "well inside: full detail alone, whole");
    v.lodDistance = d * 0.5f;
    p = tilePick(tiles[0], v, true);
    CHECK(!p.full && p.stand == &tiles[0].farMesh && p.edge == 0, "past the band: the stand-in alone, whole");
    v.lodDistance = d + 3;
    p = tilePick(tiles[2], v, true);
    CHECK(!p.full && p.edge == 0, "no full detail: never fades out what isn't there");
    v.lodBand = 0;
    p = tilePick(tiles[0], v, true);
    CHECK(p.full == &tiles[0].mesh && !p.stand && p.edge == 0, "no band: the hard switch, as before");
  }
  v.lodDistance = kLodDistance;
  v.forceFar = true;
  CHECK(tileMesh(tiles[0], v, true) == &tiles[0].farMesh, "--lod far");
  v.forceFar = false;
  v.viewRadius = 10;
  v.target = {300, 0, 300};
  CHECK(tileMesh(tiles[0], v, true) == nullptr, "out of reach of the target: nothing");
  // Shadows: from far off, scenery throws none; the land always does.
  v.viewRadius = 1e9f;
  v.target = cam.target;
  v.shadow = true;
  v.viewProj = MatrixMultiply(MatrixLookAt({30, 500, 30}, {30, 0, 30}, {0, 0, -1}), MatrixOrtho(-200, 200, -200, 200, 1, 1000));
  CHECK(tileMesh(tiles[0], v, true) == &tiles[0].mesh, "a close tile throws its shadow");
  Camera3D farCam{{30, 2000, 2500}, {30, 0, 30}, {0, 1, 0}, 18, CAMERA_PERSPECTIVE};
  v.eye = farCam.position;
  v.camViewProj = viewProjOf(farCam, 16.0f / 9.0f);
  CHECK(tileMesh(tiles[0], v, true) == nullptr, "seen from far off, scenery throws no shadow");
  CHECK(distanceTo(tiles[0].box, Vector3Scale(Vector3Add(tiles[0].box.min, tiles[0].box.max), 0.5f)) == 0,
        "inside the box is no distance");
  CHECK(std::fabs(distanceTo(tiles[0].box, Vector3Add(tiles[0].box.max, {0, 10, 0})) - 10) < 1e-3f, "above it, the height");
}

void testTrim() {
  // Tiles along a line, one 64 m column per tile, 1000 vertices each; the
  // road runs along x = 0.
  auto build = [] {
    TiledSoup ts(64, true);
    for (int i = 0; i < 12; i++) {
      Soup& s = ts.at({i * 64.0f + 32, 0, 32});
      for (int k = 0; k < 1000; k++) s.pos.push_back({i * 64.0f + 32, 0, 32}), s.col.push_back(WHITE);
    }
    return ts;
  };
  auto road = [](float x, float) { return std::fabs(x); };
  TiledSoup a = build();
  float reach = a.trimNear(5000, 200, 700, road);
  CHECK(a.nearVertexCount() == 5000, "the budget holds: %zu", a.nearVertexCount());
  CHECK(reach >= 200 && reach < 330, "full detail out to %.0f m", reach);
  TiledSoup b = build();
  b.trimNear(1000, 200, 700, road);
  CHECK(b.nearVertexCount() == 4000, "everything within the minimum reach stays, budget or not: %zu", b.nearVertexCount());
  TiledSoup c = build();
  c.trimNear(100000, 0, 300, road);
  CHECK(c.nearVertexCount() == 5000, "nothing past the maximum reach: %zu", c.nearVertexCount());

  // trimAhead gathers less, and ends with exactly what trimNear alone leaves:
  // tiles of all sizes, put in out of order, a little at a time.
  struct Rule {
    long budget;
    float minDist, maxDist;
  };
  for (const Rule& r : {Rule{60000, 200, 700}, Rule{20000, 200, 700}, Rule{1000, 0, 400}, Rule{10000000, 100, 500}}) {
    TiledSoup plain(64, true), ahead(64, true);
    ahead.trimAhead(r.budget, r.minDist, r.maxDist, road);
    size_t most = 0;
    for (int i = 0; i < 40000; i++) {
      const Vector3 p{float((long(i) * 7919) % 1600) - 800, float(i), float((i % 1600 * 1031) % 1600) - 800};
      const Color k{uint8_t(i), uint8_t(i >> 8), 0, 255};
      for (TiledSoup* t : {&plain, &ahead}) {
        t->at(p).tri(p, {p.x + 1, p.y, p.z}, {p.x, p.y, p.z + 1}, k, uint8_t(i % 3));
        t->farAt(p).tri(p, {p.x + 1, p.y, p.z}, {p.x, p.y, p.z + 1}, k);
      }
      if (i % 500 == 0) most = std::max(most, ahead.nearVertexCount()), ahead.dropShut();
    }
    const size_t all = plain.nearVertexCount();
    const float ra = plain.trimNear(r.budget, r.minDist, r.maxDist, road), rb = ahead.trimNear(r.budget, r.minDist, r.maxDist, road);
    CHECK(ra == rb, "trimmed ahead: reach %.1f, not %.1f", rb, ra);
    CHECK(most < all, "trimmed ahead: gathers less than all of it (%zu of %zu)", most, all);
    std::vector<Soup*> x = plain.soups(), y = ahead.soups();
    bool same = x.size() == y.size() && plain.farVertexCount() == ahead.farVertexCount();
    for (size_t i = 0; same && i < x.size(); i++) {
      same = x[i]->pos.size() == y[i]->pos.size() && x[i]->mat == y[i]->mat;
      for (size_t v = 0; same && v < x[i]->pos.size(); v++) same = x[i]->pos[v].y == y[i]->pos[v].y && x[i]->col[v].r == y[i]->col[v].r;
    }
    CHECK(same, "trimmed ahead: the same full detail kept (budget %ld)", r.budget);
  }
}

// Real stages, one per biome on the big rolling stages (the largest),
// against the GPU budget the stats tool reports.
struct StageWorst {
  long resident = 0, zoomed = 0, before = 0;
};

void checkStage(int b, const Stage* st, StageWorst& w) {
  {
    std::vector<Tile> land = st->terrain->layout(), props = st->scenery.soup.layout();
    CHECK(st->scenery.nearReach >= kNearReachMin, "%s: full detail reaches %.0f m", biome(BiomeId(b)).key, st->scenery.nearReach);
    CHECK(st->scenery.soup.nearVertexCount() <= size_t(kNearBudget) || st->scenery.nearReach <= kNearReachMin + 64,
          "%s: full detail inside the budget", biome(BiomeId(b)).key);
    CHECK(st->scenery.soup.farVertexCount() < 2500000, "%s: the far layer is light (%zu)", biome(BiomeId(b)).key,
          st->scenery.soup.farVertexCount());
    // On the GPU at once: the land, the far layer and full detail round the rider.
    long resident = 0;
    for (float s = 0; s <= st->course.length; s += 100) {
      Vector3 f = st->road.at(s).pos;
      long n = 0;
      for (auto& t : props) {
        float dx = std::max({t.box.min.x - f.x, 0.0f, f.x - t.box.max.x}), dz = std::max({t.box.min.z - f.z, 0.0f, f.z - t.box.max.z});
        if (std::sqrt(dx * dx + dz * dz) < kStreamIn) n += t.mesh.vertexCount;
      }
      resident = std::max(resident, n);
    }
    resident += long(st->terrain->vertexCount() + st->scenery.soup.farVertexCount());
    // The zoomed-out view: the whole block from 2.5 block-widths off.
    const Terrain& t = *st->terrain;
    float size = std::max(t.maxX - t.minX, t.maxZ - t.minZ);
    Vector3 centre{(t.minX + t.maxX) / 2, (t.baseY + t.peakY) / 2, (t.minZ + t.maxZ) / 2};
    Camera3D cam{Vector3Add(centre, {size * 0.8f, size * 1.67f, -size * 1.7f}), centre, {0, 1, 0}, 18, CAMERA_PERSPECTIVE};
    TileView v;
    v.viewProj = v.camViewProj = viewProjOf(cam, 16.0f / 9.0f);
    v.target = centre;
    v.eye = cam.position;
    long zoomed = drawnVertices(land, v, false) + drawnVertices(props, v, true);
    v.shadow = true;
    v.viewProj = MatrixMultiply(MatrixLookAt(Vector3Add(centre, {-0.55f * 1000, 0.62f * 1000, -0.56f * 1000}), centre, {0, 1, 0}),
                                MatrixOrtho(-size * 0.7, size * 0.7, -size * 0.7, size * 0.7, 1, 6000));
    zoomed += drawnVertices(land, v, false) + drawnVertices(props, v, true);
    v.forceNear = true;
    v.shadow = false;
    v.viewProj = v.camViewProj;
    long before = 2 * (drawnVertices(land, v, false) + drawnVertices(props, v, false));
    std::printf("rolling %-8s on the GPU %.2fM (all of it uploaded: %zu), zoomed-out frame %.2fM (full detail: %.2fM)\n",
                biome(BiomeId(b)).key, resident / 1e6, t.vertexCount() + st->scenery.soup.vertexCount(), zoomed / 1e6, before / 1e6);
    w.resident = std::max(w.resident, resident);
    w.zoomed = std::max(w.zoomed, zoomed);
    w.before = std::max(w.before, before);
  }
}

void checkStageBudget(const StageWorst& w) {
  // The budget: what tools/stage_stats.cpp shows, with some room for new models.
  CHECK(w.resident < 6500000, "a stage holds %ld vertices on the GPU", w.resident);
  CHECK(w.zoomed < 6500000, "the zoomed-out view draws %ld vertices", w.zoomed);
  CHECK(w.zoomed < w.before / 2, "the zoomed-out view draws under half what full detail would (%ld of %ld)",
        w.zoomed, w.before);
}


// What the riding cameras draw along real stages: chase and first person,
// which see to the horizon through a wide lens. Scene and shadow passes,
// worst frame.
void checkRoadViews(int b, int bike, const Stage* st, long worst[kCamModes]) {
  {
    std::vector<Tile> land = st->terrain->layout(), props = st->scenery.soup.layout();
    const Terrain& t = *st->terrain;
    // The land beyond the block: only its triangles count, so lay it out too.
    std::vector<Tile> skirt = t.skirtSoup().layout();
    auto ground = [&](float x, float z) { return t.heightAt(x, z); };
    long biomeWorst[kCamModes] = {0, 0}, shadowWorst = 0;
    for (float s = 0; s < st->course.length; s += 150) {
      RoadPoint rp = st->road.at(s);
      Vector3 rider = Vector3Add(rp.pos, Vector3Scale(rp.right, bike ? 0.0f : 1.2f));
      for (int m = 0; m < kCamModes; m++) {
        CamShot c = roadShot(CamMode(m), st->road, s, rider, 1, ground);
        Camera3D cam{c.eye, c.target, {0, 1, 0}, c.fovy, CAMERA_PERSPECTIVE};
        TileView v;
        v.lodDistance = lodDistanceFor(c.fovy);
        v.sceneryReach = kRoadSceneryReach;
        const float extent = 220, ahead = 70;
        v.viewProj = v.camViewProj = viewProjOf(cam, 16.0f / 9.0f, 0.3, 30000);
        v.target = cam.target;
        v.eye = cam.position;
        long nl = drawnVertices(land, v, false), np = drawnVertices(props, v, true);
        long n = nl + np;
        for (auto& k : skirt) n += boxInView(k.box, v.viewProj, 2.0f) ? k.mesh.vertexCount : 0;
        // The shadow pass: the sun's box round the view (ahead of the eye on the road).
        Vector3 fwd = Vector3Subtract(cam.target, cam.position);
        fwd.y = 0;
        Vector3 sc = Vector3Add(cam.position, Vector3Scale(Vector3Normalize(fwd), ahead));
        float back = std::max(700.0f, extent * 1.2f);
        v.shadow = true;
        v.viewProj = MatrixMultiply(MatrixLookAt(Vector3Add(sc, Vector3Scale(Vector3Normalize({-0.55f, 0.62f, -0.56f}), back)), sc, {0, 1, 0}),
                                    MatrixOrtho(-extent / 2, extent / 2, -extent / 2, extent / 2, 1, back * 2.2));
        long sh = drawnVertices(land, v, false) + drawnVertices(props, v, true);
        n += sh;
        biomeWorst[m] = std::max(biomeWorst[m], n);
        if (CamMode(m) == CamMode::Chase) shadowWorst = std::max(shadowWorst, sh);
      }
    }
    std::printf("rolling %-8s %-4s worst riding frame: chase %.2fM (its shadow pass %.2fM), first person %.2fM vertices\n",
                biome(BiomeId(b)).key, bike ? "mtb" : "road", biomeWorst[int(CamMode::Chase)] / 1e6, shadowWorst / 1e6,
                biomeWorst[int(CamMode::Cockpit)] / 1e6);
    for (int m = 0; m < kCamModes; m++) worst[m] = std::max(worst[m], biomeWorst[m]);
  }
}

void checkRoadViewBudget(const long worst[kCamModes]) {
  // The budget: the zoomed-out view's (testStages), which the Dell has to
  // manage anyway in the fly-out between stages.
  for (int m = 0; m < kCamModes; m++)
    CHECK(worst[m] < 6500000, "%s draws %ld vertices at worst", camKey(CamMode(m)), worst[m]);
}

// The big rolling stages in every biome, on the road (the stage budget
// and the riding views) and on a mountain bike's singletrack, which has
// trees and undergrowth crowding it that the road doesn't (the riding
// views). Each stage is built once and both checks look at it.
void testStagesAndViews() {
  StageWorst w;
  long worst[kCamModes] = {0, 0};
  for (int bike = 0; bike < 2; bike++)
    for (int b = 0; b < kBiomeCount; b++) {
      WorkoutSpec spec = defaultSpec(Mode::Rolling);
      spec.seed = 8;
      spec.scenery = b + 1;
      spec.bike = bike;
      Journey j(spec, false);
      auto st = buildStage(j.nextCourse(), 0);
      if (bike == 0) checkStage(b, st.get(), w);
      checkRoadViews(b, bike, st.get(), worst);
    }
  checkStageBudget(w);
  checkRoadViewBudget(worst);
}

// The render quality presets (graphics.h) against what the game drew
// before them: Medium is that, Low draws and holds less, High more, on a
// real stage seen from the chase camera.
void testQuality() {
  GraphicsPreset m = presetFor(Quality::Medium);
  CHECK(m.lodScale == 0.5f && m.streamScale == 1 && m.treeDensity == 1 && m.renderScale == 1,
        "Medium scales nothing but full detail's distance (half: the GPU probe's saving)");
  CHECK(m.roadSceneryReach == kRoadSceneryReach, "Medium's scenery reach is the game's");
  CHECK(m.roadFogEnd == roadDepth(CamMode::Chase).fogEnd, "Medium's haze is the game's");
  CHECK(m.farShadowDistance == kFarShadowDistance && TileView{}.farShadow == kFarShadowDistance, "Medium's far shadows");
  CHECK(m.shadowMap == 2048, "Medium's shadow map");
  CHECK(kLodMin * presetFor(Quality::Low).lodScale >= 100,
        "Low still draws full detail close to the road, where the riding cameras look");
  long frame[kQualityCount] = {}, resident[kQualityCount] = {};
  for (int qi = 0; qi < kQualityCount; qi++) {
    GraphicsPreset g = presetFor(Quality(qi));
    WorkoutSpec spec = defaultSpec(Mode::Rolling);
    spec.seed = 7;
    spec.scenery = int(BiomeId::Alpine) + 1;
    Journey j(spec, false);
    auto st = buildStage(j.nextCourse(), 0, true, g.treeDensity);
    std::vector<Tile> land = st->terrain->layout(), props = st->scenery.soup.layout();
    const Terrain& t = *st->terrain;
    auto ground = [&](float x, float z) { return t.heightAt(x, z); };
    for (float s = 0; s < st->course.length; s += 150) {
      RoadPoint rp = st->road.at(s);
      Vector3 rider = Vector3Add(rp.pos, Vector3Scale(rp.right, 1.2f));
      CamShot c = roadShot(CamMode::Chase, st->road, s, rider, 1, ground);
      Camera3D cam{c.eye, c.target, {0, 1, 0}, c.fovy, CAMERA_PERSPECTIVE};
      TileView v;
      v.viewProj = v.camViewProj = viewProjOf(cam, 16.0f / 9.0f, 0.3, 30000);
      v.target = cam.target;
      v.eye = cam.position;
      v.lodDistance = lodDistanceFor(c.fovy) * g.lodScale;
      v.sceneryReach = g.roadSceneryReach;
      v.farShadow = g.farShadowDistance;
      frame[qi] = std::max(frame[qi], drawnVertices(land, v, false) + drawnVertices(props, v, true));
      long n = 0;
      for (auto& k : props) {
        float dx = std::max({k.box.min.x - rider.x, 0.0f, rider.x - k.box.max.x}),
              dz = std::max({k.box.min.z - rider.z, 0.0f, rider.z - k.box.max.z});
        if (std::sqrt(dx * dx + dz * dz) < kStreamIn * g.streamScale) n += k.mesh.vertexCount;
      }
      resident[qi] = std::max(resident[qi], n);
    }
    resident[qi] += long(t.vertexCount() + st->scenery.soup.farVertexCount());
    std::printf("quality %-6s alpine chase frame %.2fM vertices, on the GPU %.2fM\n", qualityName(Quality(qi)),
                frame[qi] / 1e6, resident[qi] / 1e6);
  }
  CHECK(frame[0] < frame[1] && frame[1] < frame[2], "Low draws less than Medium, High more (%ld, %ld, %ld)", frame[0], frame[1], frame[2]);
  CHECK(resident[0] < resident[1] && resident[1] < resident[2], "and holds less or more on the GPU (%ld, %ld, %ld)",
        resident[0], resident[1], resident[2]);
  CHECK(resident[2] < 12000000, "High stays within reason for a faster card (%ld)", resident[2]);
}

// Near detail sent up on the streaming thread (Stage::streamNear, async):
// riding along, it ends up just as it would sent at once, and a stage
// freed with a batch still in flight waits for it.
void testAsyncStreaming() {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 7;
  spec.scenery = int(BiomeId::Alpine) + 1;
  spec.bike = 1;
  Journey j(spec, false);
  auto st = buildStage(j.nextCourse(), 0);
  st->upload();
  auto inRange = [&](Vector3 f) {
    long n = 0, missing = 0;
    for (const Tile& t : st->scenery.tiles) {
      if (!t.nearSrc) continue;
      float dx = std::max({t.box.min.x - f.x, 0.0f, f.x - t.box.max.x}), dz = std::max({t.box.min.z - f.z, 0.0f, f.z - t.box.max.z});
      if (std::sqrt(dx * dx + dz * dz) < kStreamIn) n++, missing += !t.mesh.gpu;
    }
    return std::make_pair(n, missing);
  };
  for (float s : {400.0f, 900.0f, 1500.0f}) {
    const Vector3 f = st->road.at(s).pos;
    const Vector3 away = st->road.at(s + 2500 > st->course.length ? 0 : s + 2500).pos;
    st->streamNear(away, 0);  // (from nothing near f: what's kept past kStreamIn depends on where it came from)
    long calls = 0;
    for (; calls < 2000; calls++) {
      st->streamNear(f, kUploadBudget, 1, true);
      if (st->nearPending == 0 && inRange(f).second == 0) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const long async = st->nearResident;
    auto [n, missing] = inRange(f);
    CHECK(missing == 0 && n > 0, "s %.0f: every near tile streamed in (%ld of %ld missing after %ld calls)", s, missing, n, calls);
    // Away (all freed) and back at once: the same.
    st->streamNear(away, 0);
    st->streamNear(f, 0);
    CHECK(st->nearResident == async, "s %.0f: streamed %ld vertices, at once %ld", s, async, st->nearResident);
  }
  // A batch in flight as the stage goes.
  st->streamNear(st->road.at(200).pos, kUploadBudget, 1, true);
  st.reset();
}

}  // namespace

// An impostor: two triangles through the tree's middle (placed, turned and
// scaled as the tree), carrying what world.hlsli needs to turn it.
void testImpostor() {
  namespace fs = std::filesystem;
  const std::string dir = std::string(TEST_TMP) + "/impostors";
  fs::remove_all(dir);
  fs::create_directories(dir);
  CHECK(!loadImpostors(dir), "no impostors without their arrays");
  for (const char* f : {"impostor_albedo.dds", "impostor_normal.dds"}) std::ofstream(dir + "/" + f) << "x";
  std::ofstream(dir + "/impostors.json")
      << R"({"models": {"oak": {"layer": 3, "centre": [0, 4, 0], "size": 9, "translucency": 0.4}}})";
  CHECK(loadImpostors(dir), "reads impostors.json");
  CHECK(impostorFor("oak") && impostorFor("oak_far") == impostorFor("oak") && !impostorFor("ash"), "found by name, and by its _far twin's");
  Soup s;
  const float yaw = 0.7f;
  Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(1.5f, 1.5f, 1.5f), MatrixRotateY(yaw)), MatrixTranslate(10, 2, -5));
  appendImpostor(s, *impostorFor("oak"), m, 1.0f);
  CHECK(s.pos.size() == 6 && s.mat.size() == 6 && s.nrm.size() == 6 && s.uv.size() == 6, "one square (no outline given): %zu vertices", s.pos.size());
  for (size_t i = 0; i < s.pos.size(); i++) {
    CHECK(s.mat[i] == kImpostorMaterial, "impostor material");
    CHECK(std::fabs(s.nrm[i].x - 13.5f) < 1e-4f && std::floor(s.nrm[i].y) == 3 && std::fabs(s.nrm[i].y - 3.4f) < 1e-3f, "size, layer, translucency");
    CHECK(std::fabs(s.nrm[i].z - yaw) < 1e-4f, "yaw %f", s.nrm[i].z);
    // The shader's centre: the corner less its offset.
    Vector3 c{s.pos[i].x - (s.uv[i].x - 0.5f) * 13.5f, s.pos[i].y - (0.5f - s.uv[i].y) * 13.5f, s.pos[i].z};
    CHECK(Vector3Distance(c, {10, 8, -5}) < 1e-3f, "centre at the tree's middle (%f %f %f)", c.x, c.y, c.z);
  }
  // With an outline, the octagon round the tree instead of the square: a fan.
  std::ofstream(dir + "/impostors.json")
      << R"({"models": {"oak": {"layer": 0, "centre": [0, 4, 0], "size": 9, "outline": [[0.3,0],[0.7,0],[1,0.3],[1,0.7],[0.7,1],[0.3,1],[0,0.7],[0,0.3]]}}})";
  CHECK(loadImpostors(dir), "reads an outline");
  Soup o;
  appendImpostor(o, *impostorFor("oak"), MatrixIdentity(), 1.0f);
  CHECK(o.pos.size() == 18, "an octagon is 6 triangles: %zu vertices", o.pos.size());
  for (size_t i = 0; i < o.pos.size(); i++) {
    Vector3 c{o.pos[i].x - (o.uv[i].x - 0.5f) * 9, o.pos[i].y - (0.5f - o.uv[i].y) * 9, o.pos[i].z};
    CHECK(Vector3Distance(c, {0, 4, 0}) < 1e-3f, "outline corner keeps the centre");
  }
  loadImpostors(dir + "/none");  // (and none again for the rest)
}

int main() {
  testImpostor();
  testStandIns();
  testTiles();
  testTrim();
  testStagesAndViews();
  testQuality();
  testAsyncStreaming();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("lod: all passed\n");
  return failures ? 1 : 0;
}

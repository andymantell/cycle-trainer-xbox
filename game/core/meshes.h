// Geometry plumbing: triangle soups with a colour per vertex, the models
// made in Blender loaded as soups, and big static meshes merged from them
// in tiles so the renderer can skip tiles out of view.
#pragma once
#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "rl.h"
#include "upload_queue.h"

struct Soup {
  std::vector<Vector3> pos;  // three per triangle
  std::vector<Color> col;    // one per vertex
  // A normal per vertex, or none (empty): then the shader takes each
  // triangle's own facing, for the flat low-poly look. Only the land has
  // them, and only with smooth shading on (see Terrain).
  std::vector<Vector3> nrm;
  // A photo material per vertex (core/material.h), or none (empty): kept
  // only once something has one, and padded with None to line up with pos.
  std::vector<uint8_t> mat;
  // Texture coordinates per vertex, or none (empty): only the textured
  // plants (a plant material, core/material.h) have them, and their own
  // normals in nrm. Kept once something has them, padded with zeros.
  std::vector<Vector2> uv;
  // A second photo material per vertex and its share (low byte the
  // material, high byte 0..255 its weight), or none (empty): where a piece
  // laid on the land must blend its materials exactly as the land under
  // it does (the trail's edges: Terrain::landLookAt). Padded with 0.
  std::vector<uint16_t> blend;

  void tri(Vector3 a, Vector3 b, Vector3 c, Color k, uint8_t material = 0) {
    pos.insert(pos.end(), {a, b, c});
    col.insert(col.end(), {k, k, k});
    if (material || !mat.empty()) {
      mat.resize(pos.size() - 3, 0);
      mat.insert(mat.end(), {material, material, material});
    }
    pad();
  }
  // A triangle whose corners differ: in colour, and in material, which the
  // shader blends across it (the higher surface showing through first).
  void tri(Vector3 a, Vector3 b, Vector3 c, const Color k[3], const uint8_t m[3]) {
    tri(a, b, c, k[0], m[0] ? m[0] : uint8_t(1));
    const size_t n = pos.size() - 3;
    for (int i = 0; i < 3; i++) col[n + i] = k[i], mat[n + i] = m[i];
  }
  // A textured triangle: normals and texture coordinates of its own.
  void tri(const Vector3 p[3], const Vector3 n[3], const Vector2 t[3], Color k, uint8_t material) {
    tri(p[0], p[1], p[2], k, material);
    nrm.resize(pos.size()), uv.resize(pos.size());
    for (int i = 0; i < 3; i++) nrm[pos.size() - 3 + i] = n[i], uv[pos.size() - 3 + i] = t[i];
  }
  // Normals and texture coordinates, where kept, line up with pos.
  void pad() {
    if (!nrm.empty()) nrm.resize(pos.size(), Vector3{0, 0, 0});
    if (!uv.empty()) uv.resize(pos.size(), Vector2{0, 0});
    if (!blend.empty()) blend.resize(pos.size(), 0);
  }
  void quad(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Color k, uint8_t material = 0) {
    tri(a, b, c, k, material);
    tri(a, c, d, k, material);
  }
  // Append a transformed copy. With sway, each vertex's alpha carries how
  // much the wind moves it (by its height in the model), for the shader.
  // material: for every vertex appended (0: s's own, if any).
  void append(const Soup& s, Matrix m, float tint = 1.0f, bool sway = false, uint8_t material = 0);
  Mesh upload() const;  // to the GPU, no indices
  Mesh upload(size_t from, size_t count, bool weld = true, bool materials = true) const;  // vertices [from, from + count) only
  // As upload(), with `mat` holding bytes of the soup's own, not materials (Mesh::materialBytes).
  Mesh uploadData() const;
  // Vertices [from, end) added after a growing mesh's own (ReserveMesh,
  // core/rl.h). False if there wasn't room.
  bool appendTo(Mesh& out, size_t from) const;
  // The poses of an animal, on one topology, as one set (rl.h UploadMorph).
  // corners: the triangles' (rl.h UploadMorph), for soups of one vertex per point.
  static Mesh uploadMorph(const std::vector<const Soup*>& poses, const std::vector<uint32_t>* corners = nullptr);
  Mesh uploadInstances() const { return upload(0, pos.size(), false, false); }  // an instance stream: no welding (Mesh::weld), its mat data (Mesh::materialBytes)
  // Queue the upload instead; `out` is filled when the job runs, so it must
  // stay put (and this soup alive) until then.
  void queueUpload(Mesh& out, UploadQueue& q) const;
};

// A .glb from assets/models, with each material's base colour baked into
// the vertices (as sRGB). Plain file reading: no GL context needed.
Soup loadPart(const std::string& name);

// A cheaper copy of a soup for seeing from far off: each colour's piece
// (trunk, canopy, roof...) is snapped to a coarse grid of its own and the
// triangles that collapse are dropped, so each piece keeps its rough
// shape and colour. `keep` is the share of triangles to aim for.
Soup simplify(const Soup& s, float keep);

// A cheaper stand-in still for trees and bushes seen from far off: each
// piece (colours close together count as one: a pine's tiers, a crown's
// shades) becomes a double pyramid filling its box, widest where the
// piece is widest, in the piece's main colour. Thin pieces (a trunk) are
// left out and the biggest piece tapers to the ground instead: a tree is
// 8 triangles.
Soup foliageStandIn(const Soup& s, const Color* leaf = nullptr);

// Every model the scenery uses, loaded once before any stage is built;
// part() and partFar() are then safe from any thread.
void preloadParts();
// preloadParts on a thread of its own, started now: the host calls it first
// thing, so the models load while the GPU and the window are set up. Any
// later preloadParts() (or part()) waits for it to finish.
void preloadPartsAsync();
const Soup& part(const std::string& name);
// A mammal's pose ("mam_...") read afresh from its file, not kept: part() on
// one keeps it (as every other model is, from the start).
Soup poseSoup(const std::string& name);
bool hasPart(const std::string& name);  // whether there is such a model
std::vector<std::string> partNames();  // every model's name, in order
// The model's far stand-in: simplify(part, kFarKeep), or for foliage
// foliageStandIn (or the simplified one, if that's smaller). No sway.
const Soup& partFar(const std::string& name, bool foliage = false);
float partSize(const std::string& name);  // its largest dimension, metres
// How far its lower part (what a wheel would hit: a trunk, a rock, a
// bush's base) reaches sideways from its origin, metres.
float partReach(const std::string& name);
// Its feet: the lowest of it at its edges, a few points round its foot
// (in its own space), to set it down on uneven land with no edge in the air.
const std::vector<Vector3>& partBase(const std::string& name);
float partHeight(const std::string& name);  // from its lowest point to its highest, metres

// Level of detail. Far stand-ins keep this share of a model's triangles;
// a placed model smaller than kFarMinSize gets none (a flower, a pebble:
// a pixel or less from where the far layer is seen). Tiles closer to the
// camera than kLodDistance draw full detail. The camera's field of view is
// narrow (18 degrees), so at 800 m a 10 m tree is still ~40 px tall on a
// 1080p screen; past that the stand-ins read the same.
constexpr float kFarKeep = 0.1f;
constexpr float kFarMinSize = 2.0f;
constexpr float kLodDistance = 800;

// Impostors: far off, a tree is a picture of itself (tools/impostors.py
// bakes them from every textured tree: frames from 8 bearings and 3
// heights, a layer of assets/materials/impostor_*.dds each). One square,
// two triangles, through the tree's middle; the vertex shader turns it to
// face the camera (and the sun, in the shadow maps) and the pixel shader
// shows the frames nearest that way, lit by their baked normals.
struct Impostor {
  int layer = 0;
  Vector3 centre{};  // the middle of the square, in the model's space
  float size = 0;    // the square's side, metres
  float translucency = 0;
  // The part of the square any view of it shows (corner coordinates, 0..1
  // across and down, convex, in order): drawn instead of the whole square,
  // so the GPU shades less empty space. Empty: the whole square.
  std::vector<Vector2> outline;
};
// Read impostors.json (written beside the arrays); false, and none, if it
// or the arrays aren't there. preloadParts() does this for the game's own.
bool loadImpostors(const std::string& dir);
// The model's impostor (a "_far" twin's is its full model's), or null.
const Impostor* impostorFor(const std::string& name);
// Its square (its outline's part of it) for the model placed by m, tinted as Soup::append would.
// Vertices: pos the corner with the square facing +z, nrm (size, layer +
// translucency, yaw), uv the corner, material kImpostorMaterial
// (world.hlsli impostorCorner undoes them).
void appendImpostor(Soup& s, const Impostor& imp, Matrix m, float tint);

// Swap one baked colour for another (within a small tolerance).
void recolour(Soup& s, Color from, Color to);

struct Tile {
  Mesh mesh{};  // full detail; empty while it isn't streamed in, or where the budget left the tile far-only
  Mesh farMesh{}; // the far stand-ins (scenery only)
  Mesh impMesh{}; // the far trees' impostors, drawn with farMesh (their own shader: SceneSink::setImpostor)
  BoundingBox box{};  // round both layers
  bool lod = false;  // has a far layer; without one (the land) `mesh` serves every distance
  // Where `mesh` comes from when full detail is streamed in round the
  // rider rather than sent with the rest (see Stage::streamNear); null if
  // the tile has none.
  const Soup* nearSrc = nullptr;
  size_t nearFrom = 0, nearCount = 0;  // the part of nearSrc that is this tile's
  // The far group this tile's far layer is also in (TiledSoup::queueUpload's
  // groups: Tile::group indexes FarGroups::first), -1 for none.
  int group = -1;
  // Which tile of its TiledSoup it is (its corner at (kx, kz) * size), for
  // the instanced trees that follow it (Scenery::treeLayer).
  int kx = 0, kz = 0;
  // What to draw, close up or from far off; null for nothing.
  const Mesh* pick(bool close) const {
    if (!lod) return mesh.vertexCount ? &mesh : nullptr;
    if (close && mesh.vertexCount) return &mesh;
    return farMesh.vertexCount ? &farMesh : impMesh.vertexCount ? &impMesh : nullptr;
  }
};

// A tile's full detail goes up in parts of at most this many vertices,
// each a Tile of its own (same box; the first has the far layer), so no
// one upload outruns a frame's budget (kUploadBudget). Dense woods made
// single tiles of 300k+ vertices: 40-60 ms frames as they streamed in
// (Scenery tour 0.1.274).
constexpr size_t kTilePart = 36000;

// The far layers of kFarGroup x kFarGroup tiles, merged, so a block of the
// scenery wholly past full detail's distance is a handful of draws rather
// than a draw (and an impostor draw) per tile: the Alpine summit sees about
// 800 scenery tiles, nearly all of them far. The same vertices again on the
// GPU as the tiles' own far layers, which draw where a block is partly near.
constexpr int kFarGroup = 4;
struct FarGroups {
  // Each group's merged far layer, then its impostors, in parts of at most
  // kTilePart vertices (as Tile, lod, with only farMesh or impMesh); a
  // group's parts are parts[first[g]] up to parts[first[g + 1]].
  std::vector<Tile> parts;
  std::vector<int> first;
  int count() const { return first.empty() ? 0 : int(first.size()) - 1; }
};
void unloadGroups(FarGroups& g);

// Static geometry bucketed into square tiles of `size` metres.
//
// With lod on, each tile has two layers: full detail (at) and the far
// stand-ins (farAt), and trimNear() can drop the full detail of the tiles
// furthest from the road to keep a stage inside a vertex budget.
class TiledSoup {
 public:
  explicit TiledSoup(float size, bool lod = false) : size_(size), lod_(lod) {}
  float size() const { return size_; }
  Soup& at(Vector3 p);     // the tile that holds p
  Soup& farAt(Vector3 p);  // its far layer (lod only)
  Soup& impAt(Vector3 p);  // its far layer's impostors (appendImpostor), kept apart for their shader
  // Keep full detail for the tiles nearest the road, nearest first: all
  // of those within minDist metres of it (by roadDist(x, z)), then more
  // while each is within maxDist and the full detail kept stays within
  // `budget` vertices; drop it from the rest. Returns the distance from
  // the road within which every tile kept its full detail.
  template <class F>
  float trimNear(long budget, float minDist, float maxDist, F roadDist);
  // The same rule from the start, for a stage that will be trimmed: full
  // detail that trimNear would drop anyway is never gathered (at() hands out
  // a soup that is thrown away), so a long stage doesn't hold twice what it
  // keeps while it's built. Call before anything is put in, dropShut() now
  // and then while no soup from at() is held (it frees what has gone over
  // the budget meanwhile), and trimNear, with the same numbers, at the end.
  void trimAhead(long budget, float minDist, float maxDist, std::function<float(float, float)> roadDist) {
    ahead_ = {budget, minDist, maxDist, std::move(roadDist)};
  }
  void dropShut();
  std::vector<Tile> upload() const;
  // Size `out` to one tile per non-empty soup now, and queue each tile's
  // upload. `out` must not be resized until the queue has run. withNear
  // false leaves full detail out (each tile's nearSrc says where it is),
  // for streaming in later.
  // groups (lod only): the far layers merged by kFarGroup x kFarGroup
  // tiles as well, and each Tile::group set.
  void queueUpload(std::vector<Tile>& out, UploadQueue& q, bool withNear = true, FarGroups* groups = nullptr) const;
  // The tiles as upload() would make them, with their boxes and vertex
  // counts but nothing on the GPU: for counting what a view would draw.
  std::vector<Tile> layout() const;
  // Give back what each tile's vectors grew past their size (Soup::append
  // grows them by doubling): call once everything is in.
  void shrink() {
    auto fit = [](Soup& s) { s.pos.shrink_to_fit(), s.col.shrink_to_fit(), s.nrm.shrink_to_fit(), s.mat.shrink_to_fit(), s.uv.shrink_to_fit(), s.blend.shrink_to_fit(); };
    for (auto& kv : tiles_) fit(kv.second.nearSoup), fit(kv.second.farSoup), fit(kv.second.impSoup);
  }
  size_t vertexCount() const;      // both layers
  size_t nearVertexCount() const;  // full detail only
  size_t farVertexCount() const;
  // Each tile's full-detail soup (the only layer, without lod).
  std::vector<const Soup*> soups() const {
    std::vector<const Soup*> out;
    for (auto& kv : tiles_) out.push_back(&kv.second.nearSoup);
    return out;
  }
  std::vector<Soup*> soups() {
    std::vector<Soup*> out;
    for (auto& kv : tiles_) out.push_back(&kv.second.nearSoup);
    return out;
  }

 private:
  struct Layers {
    Soup nearSoup, farSoup, impSoup;
    float road = -1;    // its distance from the road (tileDist), once asked
    bool shut = false;  // trimNear will drop its full detail: none is gathered
    bool empty() const { return nearSoup.pos.empty() && farSoup.pos.empty() && impSoup.pos.empty(); }
  };
  float size_;
  bool lod_;
  std::map<std::pair<int, int>, Layers> tiles_;
  struct Ahead {
    long budget = 0;
    float minDist = 0, maxDist = 0;
    std::function<float(float, float)> roadDist;  // none: everything is gathered
  } ahead_;
  float shutFrom_ = 1e9f;  // the nearest tile that has gone over the budget
  Soup spare_;             // what is put in the shut tiles goes here, and is forgotten

  // A tile's distance from the road: the nearest of a few points across it.
  template <class F>
  float tileDist(const std::pair<int, int>& key, F& roadDist) const {
    float d = 1e9f;
    for (int i = 0; i <= 4; i++)
      for (int j = 0; j <= 4; j++) d = std::min(d, float(roadDist((float(key.first) + i / 4.0f) * size_, (float(key.second) + j / 4.0f) * size_)));
    return d;
  }
};

// Whether any of a box (grown by pad) could be on screen under a combined
// view-projection matrix (raymath's MatrixMultiply(view, projection)).
// Never says no to a box that is in view; it may say yes to one just out.
bool boxInView(const BoundingBox& box, const Matrix& viewProj, float pad = 0);

template <class F>
float TiledSoup::trimNear(long budget, float minDist, float maxDist, F roadDist) {
  std::vector<std::pair<float, Layers*>> order;
  for (auto& [key, l] : tiles_)
    if (l.shut || !l.nearSoup.pos.empty()) order.push_back({l.road >= 0 ? l.road : tileDist(key, roadDist), &l});
  // (Tiles as far as each other in the map's order: dropShut must pick the same ones.)
  std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.first < b.first; });
  long kept = 0;
  float reach = maxDist;  // where the first tile without full detail is
  bool full = false;
  for (auto& [d, l] : order) {
    long n = long(l->nearSoup.pos.size());
    if (d <= minDist || (!full && !l->shut && d <= maxDist && kept + n <= budget)) {
      kept += n;
      continue;
    }
    if (!full) reach = std::min(d, maxDist);
    full = true;  // past this tile, none: full detail is one unbroken patch round the road
    l->nearSoup = Soup{};
  }
  ahead_ = {}, spare_ = Soup{};
  return reach;
}

void unloadTiles(std::vector<Tile>& tiles);  // frees both layers, empties the list

Color shade(Color c, float f);  // brightness multiply, clamped

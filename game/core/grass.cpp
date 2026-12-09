#include "grass.h"
#include "threads.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

#include "biome.h"
#include "material.h"
#include "noise.h"
#include "scene.h"

bool gGrassOn = true;
float gGrassReach = kGrassReach;
bool gFlowersOn = true;

namespace {

float smooth01(float a, float b, float x) {
  float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}

// The clump: kBlades blades round a tuft's middle, each a tapering strip
// in three steps up to a point, leaning out and curving over as it goes.
// Each blade vertex carries (the grass vertex shader, grass_vs.hlsl):
//   pos   the blade's centre line here: x, z in metres (a clump of height
//         and width 1), y the height as a fraction of the clump's
//   nrm   the way across the blade to this edge, half its width (metres)
//   col   r, g: the blade's facing (x, z, as 0..1 for -1..1); b: how light
//         (dark at the foot, in the clump's own shade); a: how dry, 0..1
//   uv    x: how far up the blade (0..1, for the wind); y: the blade's own
//         random number
constexpr int kBlades = 20;
constexpr int kBladeVerts = 15;  // five triangles
// Further off (kGrassNear on), the same tuft in half the blades, each a
// little wider and in two steps (three triangles): a third of the cost.
constexpr int kLiteBlades = 10;
// Further still (kGrassFar on), 6 blades, each one wide triangle: from
// there a blade is a pixel or two across, and the clump only roughens and
// shades the field.
constexpr int kFarBlades = 6;

Soup clumpSoup(int lod) {
  const bool lite = lod >= 1, far = lod >= 2;
  const int blades = far ? kFarBlades : lite ? kLiteBlades : kBlades;
  Soup s;
  auto r = [](int i, int k) { return hash01(i, k, 9157); };
  for (int b = 0; b < blades; b++) {
    const float a = float(b) * 2.39996f + r(b, 0), rad = 0.26f * std::sqrt(r(b, 1));
    const float bx = rad * std::cos(a), bz = rad * std::sin(a);
    const float h = 0.55f + 0.45f * r(b, 2);           // of the clump's height
    const float w = (0.008f + 0.006f * r(b, 3)) * (far ? 2.2f : lite ? 1.5f : 1.0f);         // half width at the foot (metres): a grass blade, not a flag leaf
    const float face = r(b, 4) * 6.2831853f;           // the way the blade's flat faces
    // Leaning out from the tuft's middle (and a little any way), more for the long ones.
    float lx = bx + 0.12f * (r(b, 5) - 0.5f), lz = bz + 0.12f * (r(b, 6) - 0.5f);
    float ll = std::max(std::hypot(lx, lz), 1e-3f);
    const float lean = (0.08f + 0.22f * r(b, 7)) * h;
    lx = lx / ll * lean, lz = lz / ll * lean;
    const float dry = r(b, 8) < 0.22f ? 0.6f + 0.4f * r(b, 9) : 0.15f * r(b, 9);
    const float seed = r(b, 10);
    Vector3 side{std::cos(face), 0, std::sin(face)};
    Vector3 facing{-side.z, 0, side.x};
    // Turn the facing towards the lean, so a blade bending over shows its face.
    auto at = [&](float t, float edge) {
      float bend = std::pow(t, 1.6f);
      Vector3 p{bx + lx * bend, t * h, bz + lz * bend};
      float half = w * (1 - std::pow(t, 1.4f)) * edge;
      return std::make_pair(p, Vector3{side.x * half, 0, side.z * half});
    };
    const float ts[4] = {0, 0.36f, 0.7f, 1};
    struct V {
      Vector3 p, n;
      float t;
    };
    V L[3], R[3], tip;
    for (int k = 0; k < 3; k++) {
      auto [p, sd] = at(ts[k], 1);
      L[k] = {p, Vector3Scale(sd, -1), ts[k]};
      R[k] = {p, sd, ts[k]};
    }
    tip = {at(1, 0).first, Vector3{0, 0, 0}, 1};
    auto put = [&](const V& v) {
      s.pos.push_back(v.p);
      s.nrm.push_back(v.n);
      const float light = 0.35f + 0.65f * std::pow(v.t, 0.7f);
      s.col.push_back({(unsigned char)std::lround((facing.x * 0.5f + 0.5f) * 255), (unsigned char)std::lround((facing.z * 0.5f + 0.5f) * 255),
                       (unsigned char)std::lround(light * 255), (unsigned char)std::lround(dry * 255)});
      s.uv.push_back({v.t, seed});
    };
    if (far) {
      const V* tris[1][3] = {{&L[0], &R[0], &tip}};
      for (auto& tr : tris)
        for (const V* v : tr) put(*v);
      continue;
    }
    if (lite) {
      // (Two steps: the foot, halfway, the tip.)
      auto [pm, sm] = at(0.5f, 1);
      L[1] = {pm, Vector3Scale(sm, -1), 0.5f}, R[1] = {pm, sm, 0.5f};
      const V* tris[3][3] = {{&L[0], &R[0], &L[1]}, {&R[0], &R[1], &L[1]}, {&L[1], &R[1], &tip}};
      for (auto& tr : tris)
        for (const V* v : tr) put(*v);
      continue;
    }
    const V* tris[5][3] = {{&L[0], &R[0], &L[1]}, {&R[0], &R[1], &L[1]}, {&L[1], &R[1], &L[2]}, {&R[1], &R[2], &L[2]}, {&L[2], &R[2], &tip}};
    for (auto& tr : tris)
      for (const V* v : tr) put(*v);
  }
  return s;
}

std::mutex gClumpM;
Mesh gClump[3]{};
bool gClumpSent = false;

}  // namespace

int grassClumpVertices() { return kBlades * kBladeVerts; }

const Mesh& grassClump(int lod) {
  std::lock_guard<std::mutex> l(gClumpM);
  if (!gClumpSent) {
    gClumpSent = true;
    for (int k = 0; k < 3; k++) gClump[k] = clumpSoup(k).upload();
  }
  return gClump[std::clamp(lod, 0, 2)];
}

namespace {

Color hexc(unsigned v) { return {(unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v, 255}; }

// How the grass grows in each biome, after its reference photos
// (project files game/reference/): how thick, how tall, how dry, and
// which wild flowers stand in it. A biome with want 0 has none (yet).
struct GrassLook {
  float want = 0;           // the most of the grid's points that get a clump
  float hMin = 0.26f, hMax = 0.52f;  // clump height range (metres), before drifts and trampling
  float tussock = 0;        // 0: an even sward; 1: tussocks with bare-ish gaps between (moor grass)
  float dry = 0;            // 0..1: how far the clumps go over to straw from the land's own colour
  float green = 1;          // the clump's colour times this in g (a little lusher than the photo: > 1)
  float flowers = 0;        // flower clumps per grass clump, at most (in drifts)
  int nPal = 0;
  Color pal[4]{};           // the flowers' heads (sRGB)
  bool onGround = false;    // also on Material::Ground (the savanna's red earth is Dirt, kept bare)
  bool onSand = false, onSnow = false;  // also on sand (the dunes' flats), on snow (stalks through it)
  bool flatOnly = false;    // only on level ground (n.y > 0.95): not a dune's slip face
  bool greenOnly = false;   // only where the land is green (a volcano's lower slopes, not its lava)
  Color own{0, 0, 0, 0};    // a > 0: the clumps' colour instead of the land's (snow and sand aren't grass-coloured)
};

GrassLook lookOf(BiomeId b) {
  GrassLook g;
  switch (b) {
    case BiomeId::Autumn:
    case BiomeId::Spring:
      g.want = 1, g.hMin = 0.26f, g.hMax = 0.52f;
      if (b == BiomeId::Spring) g.flowers = 0.05f, g.nPal = 2, g.pal[0] = hexc(0xf2f0e4), g.pal[1] = hexc(0xe8c63a);  // stitchwort, buttercups
      break;
    case BiomeId::Alpine:
      // Summer pasture: a thick, even sward a hand to shin high, starred
      // with buttercups, ox-eye daisies, clover and bellflowers.
      g.want = 1, g.hMin = 0.18f, g.hMax = 0.42f, g.green = 1.04f;
      g.flowers = 0.22f, g.nPal = 4, g.pal[0] = hexc(0xf0cf2a), g.pal[1] = hexc(0xf4f2ea), g.pal[2] = hexc(0xb05a8e), g.pal[3] = hexc(0x6a62c0);
      break;
    case BiomeId::Fjord:
      // Rough, dark, wet grass over thin soil; a few white and yellow.
      g.want = 0.9f, g.hMin = 0.2f, g.hMax = 0.45f, g.tussock = 0.35f, g.dry = 0.1f;
      g.flowers = 0.05f, g.nPal = 2, g.pal[0] = hexc(0xeeeee6), g.pal[1] = hexc(0xe2c43a);
      break;
    case BiomeId::Moor:
      // Purple moor grass and rushes: knee-high tussocks, straw-pale.
      g.want = 0.95f, g.hMin = 0.32f, g.hMax = 0.62f, g.tussock = 0.8f, g.dry = 0.55f;
      break;
    case BiomeId::Coast:
    case BiomeId::CoastPath:
      // Wind-cut cliff-top turf: short, with thrift, sea campion and
      // bird's-foot trefoil in it.
      g.want = 0.95f, g.hMin = 0.12f, g.hMax = 0.32f, g.tussock = 0.2f, g.dry = 0.15f;
      g.flowers = 0.12f, g.nPal = 3, g.pal[0] = hexc(0xe48aae), g.pal[1] = hexc(0xf2f0e8), g.pal[2] = hexc(0xe8b42a);
      break;
    case BiomeId::Tuscany:
      // Field margins and pasture going over in the heat; poppies.
      g.want = 0.85f, g.hMin = 0.25f, g.hMax = 0.55f, g.dry = 0.4f;
      g.flowers = 0.1f, g.nPal = 2, g.pal[0] = hexc(0xd8281e), g.pal[1] = hexc(0xf2f0e8);
      break;
    case BiomeId::Sakura:
      g.want = 0.8f, g.hMin = 0.15f, g.hMax = 0.35f;
      break;
    case BiomeId::Savanna:
      // Red oat grass in the dry season: waist-high, tawny, in tufts.
      g.want = 0.9f, g.hMin = 0.4f, g.hMax = 0.85f, g.tussock = 0.5f, g.dry = 0.35f, g.onGround = true;
      break;
    case BiomeId::Canyon:
      // The Colorado Plateau's desert grasses (galleta, Indian ricegrass):
      // pale, wiry bunches a stride or more apart on the stony soil, a few
      // globemallow and desert marigold among them.
      g.want = 0.16f, g.hMin = 0.22f, g.hMax = 0.48f, g.tussock = 1, g.onGround = true, g.own = hexc(0xbfae84);
      g.flowers = 0.05f, g.nPal = 2, g.pal[0] = hexc(0xe0682a), g.pal[1] = hexc(0xe8c832);
      break;
    case BiomeId::Provence:
      // Dry grass of the garrigue between the fields (the rows stay bare
      // earth), going over in July; poppies, broom-yellow, wild carrot.
      g.want = 0.6f, g.hMin = 0.2f, g.hMax = 0.45f, g.tussock = 0.45f, g.dry = 0.5f, g.onGround = true;
      g.flowers = 0.07f, g.nPal = 3, g.pal[0] = hexc(0xd42a20), g.pal[1] = hexc(0xe8c02a), g.pal[2] = hexc(0xf0eee2);
      break;
    case BiomeId::Volcano:
      // Rotorua: rough grass in the open, along the bush's edges and the
      // lakes; none on the needle floor under the trees or the steaming
      // ground (the land isn't green there).
      g.want = 0.75f, g.hMin = 0.22f, g.hMax = 0.5f, g.tussock = 0.35f, g.dry = 0.1f, g.greenOnly = true;
      break;
    case BiomeId::Dunes:
      // The Schoorl dunes' grey dune grassland: thin, wiry grass and sand
      // sedge, grey-green and straw, ankle to shin high, in tufts with the
      // sand between; none on the bare blowouts or the needles under the
      // pines (they aren't the Grass material). A few hawkweeds and dune
      // pansies.
      g.want = 0.8f, g.hMin = 0.16f, g.hMax = 0.4f, g.tussock = 0.55f, g.dry = 0.6f, g.green = 0.93f;  // (grey, not a lawn: CI stills read too green)
      g.flowers = 0.04f, g.nPal = 2, g.pal[0] = hexc(0xe8c834), g.pal[1] = hexc(0xb8a8d8);
      break;
    case BiomeId::Winter:
      // Dead grass and sedge stalks standing through the snow by the trail.
      g.want = 0.03f, g.hMin = 0.12f, g.hMax = 0.32f, g.tussock = 1, g.onSnow = true, g.own = hexc(0xa48c62);
      break;
    default: break;  // (rainforest: its floor is litter; snow, sand, rock, the city: none)
  }
  return g;
}

}  // namespace

bool grassIn(BiomeId b) { return lookOf(b).want > 0; }

namespace {

// The flower clump: a few stalks, each with a small round head (a fan of
// triangles facing up). Its vertices are as the grass clump's, but a head's
// have uv.y 2 + the stalk's random number, which grass_vs.hlsl colours with
// the instance's colour, and a stalk's 1 + it (green).
constexpr int kStalks = 7, kLiteStalks = 4;
constexpr int kHeadTris = 4;  // (the disc on top; and the two diamonds, 4 more)

Soup flowerSoup(bool lite) {
  Soup s;
  const int stalks = lite ? kLiteStalks : kStalks;
  auto r = [](int i, int k) { return hash01(i, k, 7411); };
  for (int b = 0; b < stalks; b++) {
    const float a = float(b) * 2.39996f + r(b, 0), rad = 0.16f * std::sqrt(r(b, 1));
    const float bx = rad * std::cos(a), bz = rad * std::sin(a);
    const float h = 0.7f + 0.3f * r(b, 2);
    const float face = r(b, 4) * 6.2831853f;
    const float lean = 0.06f * r(b, 5);
    const float tx = bx + lean * std::cos(a), tz = bz + lean * std::sin(a);
    const float seed = r(b, 10);
    const float w = lite ? 0.006f : 0.004f;
    Vector3 side{std::cos(face) * w, 0, std::sin(face) * w};
    auto put = [&](Vector3 p, Vector3 n, float t, float light, float uvy) {
      s.pos.push_back(p);
      s.nrm.push_back(n);
      s.col.push_back({(unsigned char)std::lround((-side.z / w * 0.5f + 0.5f) * 255), (unsigned char)std::lround((side.x / w * 0.5f + 0.5f) * 255),
                       (unsigned char)std::lround(light * 255), 20});
      s.uv.push_back({t, uvy});
    };
    // The stalk: one thin triangle to the head.
    Vector3 foot{bx, 0, bz}, top{tx, h, tz};
    put(foot, Vector3Scale(side, -1), 0, 0.35f, 1 + seed);
    put(foot, side, 0, 0.35f, 1 + seed);
    put(top, Vector3{0, 0, 0}, 1, 0.9f, 1 + seed);
    // The head: two small crossed diamonds standing up (seen from the
    // saddle, low across the field) and a disc on top (seen from above),
    // their width pushed out by the "side" (so the shader widens it far
    // off as it does a blade), their height a fraction of the stalk's.
    const float hr = (lite ? 0.03f : 0.024f) * (0.8f + 0.4f * r(b, 6)), vr = 0.07f;
    for (int d = 0; d < 2; d++) {
      const float da = face + 1.5707963f * float(d);
      const Vector3 o{std::cos(da) * hr, 0, std::sin(da) * hr};
      const Vector3 t1{tx, h + vr, tz}, mid{tx, h, tz}, b1{tx, h - vr, tz};
      put(t1, Vector3{0, 0, 0}, 1, 1, 2 + seed), put(mid, Vector3Scale(o, -1), 1, 1, 2 + seed), put(mid, o, 1, 1, 2 + seed);
      put(b1, Vector3{0, 0, 0}, 1, 0.8f, 2 + seed), put(mid, o, 1, 1, 2 + seed), put(mid, Vector3Scale(o, -1), 1, 1, 2 + seed);
    }
    for (int k = 0; k < kHeadTris; k++) {
      float a0 = 6.2831853f * float(k) / kHeadTris, a1 = 6.2831853f * float(k + 1) / kHeadTris;
      const Vector3 cap{tx, h + vr * 0.6f, tz};
      put(cap, Vector3{0, 0, 0}, 1, 1, 2 + seed);
      put(cap, Vector3{std::cos(a1) * hr, 0, std::sin(a1) * hr}, 1, 1, 2 + seed);
      put(cap, Vector3{std::cos(a0) * hr, 0, std::sin(a0) * hr}, 1, 1, 2 + seed);
    }
  }
  return s;
}

std::mutex gFlowerM;
Mesh gFlower[2]{};
bool gFlowerSent = false;

}  // namespace

const Mesh& flowerClump(bool lite) {
  std::lock_guard<std::mutex> l(gFlowerM);
  if (!gFlowerSent) {
    gFlowerSent = true;
    gFlower[0] = flowerSoup(false).upload();
    gFlower[1] = flowerSoup(true).upload();
  }
  return gFlower[lite ? 1 : 0];
}

int flowerClumpVertices() { return kStalks * (3 + 12 + 3 * kHeadTris); }

// Each instance (the GPU's second vertex stream; grass_vs.hlsl):
//   pos  where the clump stands (on the land)
//   nrm  x: its turn (radians), y: its height (metres), z: its width (of 1)
//   col  its colour (sRGB) in rgb; a: its rank, 0..1, the order in which
//        clumps thin out with distance (a random number)
//   uv   the land's normal there, x and z (its y follows)
Grass buildGrass(const Course& c, const Road& road, const Terrain& t, const std::vector<Vector4>& scatter,
                 const std::function<bool(float, float)>& keepOff) {
  Grass g;
  const Biome& B = biome(c.biome);
  const GrassLook L = lookOf(B.id);
  if (L.want <= 0) return g;
  const bool trail = c.bike == Bike::Mtb;
  const float hw = road.width / 2;
  const uint32_t seed = c.seed + 977;

  // The rocks and plants, by 4 m square, so the grass can keep out from under them.
  std::map<std::pair<int, int>, std::vector<Vector4>> near;
  for (const Vector4& sc : scatter) {
    const float r = std::min(sc.z * 0.6f, 1.6f);
    if (r < 0.15f) continue;
    near[{int(std::floor(sc.x / 4)), int(std::floor(sc.y / 4))}].push_back({sc.x, sc.y, r, 0});
  }
  auto underSomething = [&](float x, float z) {
    const int ix = int(std::floor(x / 4)), iz = int(std::floor(z / 4));
    for (int dz = -1; dz <= 1; dz++)
      for (int dx = -1; dx <= 1; dx++) {
        auto it = near.find({ix + dx, iz + dz});
        if (it == near.end()) continue;
        for (const Vector4& q : it->second)
          if ((x - q.x) * (x - q.x) + (z - q.y) * (z - q.y) < q.z * q.z) return true;
      }
    return false;
  };

  std::map<std::pair<int, int>, size_t> chunkOf, flowerOf;
  // Sparse tufts (desert, snow) in squares three times as wide: a square's
  // draw costs about the same however few clumps it holds.
  const float chunk = L.want < 0.2f ? 3 * kGrassChunk : kGrassChunk;
  auto put = [&](std::vector<GrassChunk>& list, std::map<std::pair<int, int>, size_t>& of, float x, float y, float z, Vector3 shape, Color col,
                 Vector3 n) {
    auto key = std::make_pair(int(std::floor(x / chunk)), int(std::floor(z / chunk)));
    auto it = of.find(key);
    if (it == of.end()) {
      it = of.emplace(key, list.size()).first;
      list.emplace_back();
      list.back().box = {{x, y, z}, {x, y, z}};
    }
    GrassChunk& ck = list[it->second];
    ck.inst.pos.push_back({x, y - 0.03f, z});
    ck.inst.nrm.push_back(shape);
    ck.inst.col.push_back(col);
    ck.inst.uv.push_back({n.x, n.z});
    ck.box.min = Vector3Min(ck.box.min, {x - 0.5f, y, z - 0.5f});
    ck.box.max = Vector3Max(ck.box.max, {x + 0.5f, y + shape.y, z + 0.5f});
    ck.count++;
  };
  // Only the land's cells near the road: then the grid within each. A row
  // of cells at a time on every core, each row's clumps kept in order, then
  // put in their chunks row by row: the same grass as built on one thread.
  struct Clump {
    bool flower;
    float x, y, z;
    Vector3 shape;
    Color col;
    Vector3 n;
  };
  const float cell = t.cell();
  const int per = std::max(1, int(std::ceil(cell / kGrassStep)));
  const float step = cell / float(per);
  int rows = 0;
  for (float cz = t.minZ; cz < t.maxZ; cz += cell) rows++;
  std::vector<std::vector<Clump>> byRow(static_cast<size_t>(rows));
  // On every core only for a stage the rider waits for (a load). The stage
  // built ahead keeps to its one thread: the grass on all of them while
  // riding cost the tour six 42-94 ms frames (ce1d3c7).
  auto rowsOn = [&](const std::function<void(int)>& fn) {
    if (thisThreadLowered()) {
      for (int r = 0; r < rows; r++) fn(r);
    } else {
      parallelRows(rows, fn);
    }
  };
  rowsOn([&](int row) {
    std::vector<Clump>& out = byRow[size_t(row)];
    float cz = t.minZ;
    for (int i = 0; i < row; i++) cz += cell;  // (as the one-thread loop added it up)
    for (float cx = t.minX; cx < t.maxX; cx += cell) {
      if (t.roadDistAt(cx + cell / 2, cz + cell / 2) > kGrassBand + cell) continue;
      for (int jz = 0; jz < per; jz++)
        for (int jx = 0; jx < per; jx++) {
          const int gx = int(std::lround((cx - t.minX) / step)) + jx, gz = int(std::lround((cz - t.minZ) / step)) + jz;
          const float x = cx + (float(jx) + hash01(gx, gz, seed)) * step, z = cz + (float(jz) + hash01(gx, gz, seed + 1)) * step;
          if (!t.inside(x, z, 1)) continue;
          const float rd = t.roadDistAt(x, z);
          if (rd > kGrassBand) continue;
          // Off the road and its verge; on a trail, off the worn line, and
          // trodden short beside it.
          if (!trail && rd < hw + 0.5f) continue;
          // (And off the mud, trodden out wide either side of the line, and
          // short where riders have pushed round its edges: mud.h.)
          const float mudHere = trail && rd < 2 ? t.mudAt(t.roadSAt(x, z)) : 0.0f;
          if (trail) {
            // Not cut off along a line (Andy, 2026-12-08: the trail looked
            // "drawn or cut into the terrain"): the grass starts a ragged
            // distance off the worn line and thins in over half a metre,
            // a clump here and there close in. (keepOff measures the worn
            // line exactly.)
            const float edge = 0.34f + 0.1f * noise2(x * 1.3f, z * 1.3f, seed + 21) + 0.45f * mudHere;
            if (rd < edge) continue;
            const float thin = smooth01(edge, edge + 0.6f, rd);
            if (hash01(gx, gz, seed + 22) > 0.2f + 0.8f * thin) continue;
          }
          uint8_t m = 0;
          Color ground = t.groundAt(x, z, &m);
          if (m != mat(Material::Grass) && !(L.onGround && m == mat(Material::Ground)) && !(L.onSand && m == mat(Material::Sand)) &&
              !(L.onSnow && m == mat(Material::Snow)))
            continue;  // (not rock, earth, tarmac, or what the biome keeps bare)
          if (L.greenOnly && !(ground.g > ground.r + 12 && ground.g > 70)) continue;
          const float y = t.surfaceAt(x, z);
          if (y < t.waterY + 0.9f || t.riverAt(x, z) > 0.3f || t.gullyAt(x, z) > 0.45f || t.channelAt(x, z) > 0.2f) continue;
          const Vector3 n = t.normalAt(x, z);
          if (n.y < (L.flatOnly ? 0.95f : 0.72f)) continue;
          if (t.form.bridgeAt(t.roadSAt(x, z), 6) && rd < 8) continue;
          const float r = hash01(gx, gz, seed + 2);
          // How thick it grows here: meadow grass in drifts, thin under
          // the woods (where the floor is leaves), on its own path's edge.
          float want = 0.55f + 0.45f * smooth01(-0.3f, 0.3f, fbm(x * 0.07f, z * 0.07f, seed + 3, 2));
          float tall = 0.75f + 0.25f * smooth01(-0.35f, 0.35f, fbm(x * 0.04f, z * 0.04f, seed + 4, 2));
          if (L.tussock > 0) {
            // Tussocks: tight knots of grass a stride apart, thinner between.
            const float knot = smooth01(-0.1f, 0.45f, fbm(x * 0.9f, z * 0.9f, seed + 10, 2));
            want *= 1 - L.tussock * 0.7f * (1 - knot);
            tall *= 1 - L.tussock * 0.45f * (1 - knot);
          }
          if (englishWoods(B.id)) {
            // (terrain.cpp's woods: where its floor turns to leaf litter.)
            const float wood = smooth01(0.25f, 0.6f, woodsAt(c, x, z));
            // (None out on the leaf litter itself: a few tufts only at the wood's edge.)
            want *= 1 - smooth01(0.15f, 0.55f, wood);
            tall *= 1 - 0.35f * wood;
          }
          if (B.id == BiomeId::Alpine && y < t.treeLine + 20) {
            // (terrain.cpp's spruce woods: a dark floor of needles and moss.)
            float wood = smooth01(0.3f, 0.65f, smooth01(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, c.seed + 103, 3)));
            wood *= 1 - smooth01(t.treeLine - 40, t.treeLine + 20, y);
            want *= 1 - smooth01(0.2f, 0.6f, wood);
          }
          if (B.id == BiomeId::Alpine && y > t.treeLine) tall *= 0.65f;  // (turf above the trees, grazed and wind-cut)
          if (B.heath) {
            // (terrain.cpp's heather patches: heather there, not grass.)
            const float hp = fbm(x * 0.03f, z * 0.03f, c.seed + 45, 2);
            want *= 1 - 0.75f * smooth01(0.05f, 0.35f, std::fabs(hp)) * (B.id == BiomeId::Moor ? 1.0f : 0.5f);
          }
          if (B.fields && n.y > 0.9f && rd > hw + 5) {
            // A crop field is the crop (wheat, stubble, plough, rows); only
            // its margins and the pasture fields are grass.
            float edge;
            const int f = fieldAt(x, z, c.seed, B.lavender, &edge);
            if (f >= 0 && f != 1 && edge < 0.46f) continue;
          }
          if (B.id == BiomeId::Savanna) {
            // Grazed short in patches (terrain.cpp's pale "grazed" noise).
            const float grazed = fbm(x * 0.03f, z * 0.03f, c.seed + 132, 2);
            tall *= 1 - 0.55f * smooth01(0.1f, 0.4f, grazed);
          }
          if (trail) tall *= 0.3f + 0.7f * smooth01(0.45f + 0.5f * mudHere, 1.8f + 0.6f * mudHere, rd);
          // Where the road runs through woods the trees close in over it
          // (scenery.cpp): shade, leaves and roots, not a meadow.
          if (rd < 120) {
            const float woods = t.form.weight(Setting::Woods, t.roadSAt(x, z));
            want *= 1 - 0.9f * woods;
          }
          want *= L.want;
          if (r > want) continue;
          if (underSomething(x, z) || (keepOff && keepOff(x, z))) continue;

          const float k = hash01(gx, gz, seed + 5);
          float H = (L.hMin + (L.hMax - L.hMin) * k) * tall;
          if (H < 0.06f) continue;  // (trodden to nothing: the land's texture is enough)
          // The land's own colour, a little lighter and varied clump to
          // clump (so the meadow meets the bare texture past the reach
          // unseen), gone over towards straw where the biome is dry.
          const float v = 0.92f + 0.18f * hash01(gx, gz, seed + 6);
          const float dry = std::clamp(L.dry * (0.6f + 0.8f * hash01(gx, gz, seed + 11)), 0.0f, 1.0f);
          if (L.own.a > 0) ground = L.own;  // (snow and sand aren't the grass's colour)
          const float luma = 0.3f * ground.r + 0.55f * ground.g + 0.15f * ground.b;
          auto ch = [&](unsigned char c0, float mul, float strawMul) {
            const float straw = luma * strawMul;
            return (unsigned char)std::clamp(std::lround((float(c0) + (straw - float(c0)) * dry) * v * mul), 0L, 255L);
          };
          Color col{ch(ground.r, 1.04f, 1.12f), ch(ground.g, 1.04f * L.green, 1.02f), ch(ground.b, 0.95f, 0.72f), (unsigned char)std::lround(hash01(gx, gz, seed + 7) * 255)};
          out.push_back({false, x, y, z, {hash01(gx, gz, seed + 8) * 6.2831853f, H, 0.85f + 0.35f * hash01(gx, gz, seed + 9)}, col, n});

          // Wild flowers, in drifts, standing just above the grass.
          if (L.flowers > 0 && L.nPal > 0 && rd > 0.8f) {
            const float drift = smooth01(0.0f, 0.5f, fbm(x * 0.05f, z * 0.05f, seed + 20, 2));
            const float fr = hash01(gx, gz, seed + 21);
            if (fr < L.flowers * (0.15f + 0.85f * drift)) {
              // (One kind to a patch, a few metres across, as they seed.)
              const float kind = 0.5f + 0.5f * fbm(x * 0.18f, z * 0.18f, seed + 22 + uint32_t(gx & 1), 1);
              const Color fc = L.pal[std::clamp(int(kind * float(L.nPal)), 0, L.nPal - 1)];
              const float fv = 0.9f + 0.2f * hash01(gx, gz, seed + 23);
              Color c2{(unsigned char)std::clamp(std::lround(fc.r * fv), 0L, 255L), (unsigned char)std::clamp(std::lround(fc.g * fv), 0L, 255L),
                       (unsigned char)std::clamp(std::lround(fc.b * fv), 0L, 255L), (unsigned char)std::lround(hash01(gx, gz, seed + 24) * 255)};
              const float ox = (hash01(gx, gz, seed + 25) - 0.5f) * step * 0.6f, oz = (hash01(gx, gz, seed + 26) - 0.5f) * step * 0.6f;
              out.push_back({true, x + ox, y, z + oz, {hash01(gx, gz, seed + 27) * 6.2831853f, std::max(H * 1.05f, 0.14f) + 0.06f, 1.0f}, c2, n});
            }
          }
        }
    }
  });
  for (const std::vector<Clump>& row : byRow)
    for (const Clump& k : row) {
      if (k.flower) {
        put(g.flowers, flowerOf, k.x, k.y, k.z, k.shape, k.col, k.n);
        g.flowerCount++;
      } else {
        put(g.chunks, chunkOf, k.x, k.y, k.z, k.shape, k.col, k.n);
        g.instances++;
      }
    }
  return g;
}

void Grass::queueUpload(UploadQueue& q) {
  q.add(grassClumpVertices(), [] { grassClump(0); });
  if (!flowers.empty()) q.add(flowerClumpVertices(), [] { flowerClump(); });
  for (auto* list : {&chunks, &flowers})
    for (GrassChunk& ck : *list)
      q.add(ck.count, [&ck] {
        ck.mesh = ck.inst.uploadInstances();
        ck.inst = Soup{};  // (the GPU's copy is the one kept)
      });
}

void Grass::unload() {
  for (auto* list : {&chunks, &flowers})
    for (GrassChunk& ck : *list) UnloadMesh(ck.mesh), ck.mesh = Mesh{};
}

void drawGrass(Grass& g, SceneSink& out, Vector3 eye, const Matrix& viewProj, bool flowers) {
  if (!gGrassOn) return;
  auto each = [&](std::vector<GrassChunk>& list, const Mesh& full, const Mesh& lite, const Mesh& far, float reach) {
    if (!full.gpu || !lite.gpu || !far.gpu) return;
    for (GrassChunk& ck : list) {
      if (!ck.mesh.gpu) continue;
      const float dx = std::max({ck.box.min.x - eye.x, 0.0f, eye.x - ck.box.max.x}),
                  dz = std::max({ck.box.min.z - eye.z, 0.0f, eye.z - ck.box.max.z});
      const float d2 = dx * dx + dz * dz;
      if (d2 > reach * reach) continue;
      if (!boxInView(ck.box, viewProj, 1.0f)) continue;
      out.drawGrass(d2 < kGrassNear * kGrassNear ? full : d2 < kGrassFar * kGrassFar ? lite : far, ck.mesh);
    }
  };
  each(g.chunks, grassClump(0), grassClump(1), grassClump(2), gGrassReach);
  if (flowers && gFlowersOn && !g.flowers.empty()) each(g.flowers, flowerClump(false), flowerClump(true), flowerClump(true), gGrassReach);
}

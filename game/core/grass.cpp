#include "grass.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

#include "biome.h"
#include "material.h"
#include "noise.h"
#include "scene.h"

bool gGrassOn = true;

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

Soup clumpSoup(bool lite) {
  const int blades = lite ? kLiteBlades : kBlades;
  Soup s;
  auto r = [](int i, int k) { return hash01(i, k, 9157); };
  for (int b = 0; b < blades; b++) {
    const float a = float(b) * 2.39996f + r(b, 0), rad = 0.26f * std::sqrt(r(b, 1));
    const float bx = rad * std::cos(a), bz = rad * std::sin(a);
    const float h = 0.55f + 0.45f * r(b, 2);           // of the clump's height
    const float w = (0.008f + 0.006f * r(b, 3)) * (lite ? 1.5f : 1.0f);         // half width at the foot (metres): a grass blade, not a flag leaf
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
Mesh gClump[2]{};
bool gClumpSent = false;

}  // namespace

int grassClumpVertices() { return kBlades * kBladeVerts; }

const Mesh& grassClump(bool lite) {
  std::lock_guard<std::mutex> l(gClumpM);
  if (!gClumpSent) {
    gClumpSent = true;
    gClump[0] = clumpSoup(false).upload();
    gClump[1] = clumpSoup(true).upload();
  }
  return gClump[lite ? 1 : 0];
}

// The biomes whose open ground has blades so far: the pilot (Autumn woods),
// to be timed on the Xbox before the rest.
bool grassIn(BiomeId b) { return b == BiomeId::Autumn; }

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
  if (!grassIn(B.id)) return g;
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

  std::map<std::pair<int, int>, size_t> chunkOf;
  // Only the land's cells near the road: then the grid within each.
  const float cell = t.cell();
  const int per = std::max(1, int(std::ceil(cell / kGrassStep)));
  const float step = cell / float(per);
  for (float cz = t.minZ; cz < t.maxZ; cz += cell)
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
          if (trail && rd < 0.4f) continue;  // (keepOff measures the worn line exactly)
          uint8_t m = 0;
          Color ground = t.groundAt(x, z, &m);
          if (m != mat(Material::Grass)) continue;  // (not rock, earth, sand, snow or tarmac)
          const float y = t.surfaceAt(x, z);
          if (y < t.waterY + 0.9f || t.riverAt(x, z) > 0.3f || t.gullyAt(x, z) > 0.45f || t.channelAt(x, z) > 0.2f) continue;
          const Vector3 n = t.normalAt(x, z);
          if (n.y < 0.72f) continue;
          if (t.form.bridgeAt(t.roadSAt(x, z), 6) && rd < 8) continue;
          const float r = hash01(gx, gz, seed + 2);
          // How thick it grows here: meadow grass in drifts, thin under
          // the woods (where the floor is leaves), on its own path's edge.
          float want = 0.55f + 0.45f * smooth01(-0.3f, 0.3f, fbm(x * 0.07f, z * 0.07f, seed + 3, 2));
          float tall = 0.75f + 0.25f * smooth01(-0.35f, 0.35f, fbm(x * 0.04f, z * 0.04f, seed + 4, 2));
          if (B.id == BiomeId::Autumn) {
            // (terrain.cpp's woods: where its floor turns to leaf litter.)
            const float wood = smooth01(0.25f, 0.6f, smooth01(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, c.seed + 103, 3)));
            // (None out on the leaf litter itself: a few tufts only at the wood's edge.)
            want *= 1 - smooth01(0.15f, 0.55f, wood);
            tall *= 1 - 0.35f * wood;
          }
          if (trail) tall *= 0.3f + 0.7f * smooth01(0.45f, 1.8f, rd);
          // Where the road runs through woods the trees close in over it
          // (scenery.cpp): shade, leaves and roots, not a meadow.
          if (rd < 120) {
            const float woods = t.form.weight(Setting::Woods, t.roadSAt(x, z));
            want *= 1 - 0.9f * woods;
          }
          if (r > want) continue;
          if (underSomething(x, z) || (keepOff && keepOff(x, z))) continue;

          const float k = hash01(gx, gz, seed + 5);
          float H = (0.26f + 0.26f * k) * tall;
          // Tawny autumn grass from the land's own colour, a little lighter
          // and varied clump to clump.
          const float v = 0.92f + 0.18f * hash01(gx, gz, seed + 6);
          auto ch = [&](unsigned char c0, float mul) { return (unsigned char)std::clamp(std::lround(float(c0) * v * mul), 0L, 255L); };
          Color col{ch(ground.r, 1.04f), ch(ground.g, 1.04f), ch(ground.b, 0.95f), (unsigned char)std::lround(hash01(gx, gz, seed + 7) * 255)};

          auto key = std::make_pair(int(std::floor(x / kGrassChunk)), int(std::floor(z / kGrassChunk)));
          auto it = chunkOf.find(key);
          if (it == chunkOf.end()) {
            it = chunkOf.emplace(key, g.chunks.size()).first;
            g.chunks.emplace_back();
            g.chunks.back().box = {{x, y, z}, {x, y, z}};
          }
          GrassChunk& ck = g.chunks[it->second];
          ck.inst.pos.push_back({x, y - 0.03f, z});
          ck.inst.nrm.push_back({hash01(gx, gz, seed + 8) * 6.2831853f, H, 0.85f + 0.35f * hash01(gx, gz, seed + 9)});
          ck.inst.col.push_back(col);
          ck.inst.uv.push_back({n.x, n.z});
          ck.box.min = Vector3Min(ck.box.min, {x - 0.5f, y, z - 0.5f});
          ck.box.max = Vector3Max(ck.box.max, {x + 0.5f, y + H, z + 0.5f});
          ck.count++;
          g.instances++;
        }
    }
  return g;
}

void Grass::queueUpload(UploadQueue& q) {
  q.add(grassClumpVertices(), [] { grassClump(); });
  for (GrassChunk& ck : chunks)
    q.add(ck.count, [&ck] {
      ck.mesh = ck.inst.upload();
      ck.inst = Soup{};  // (the GPU's copy is the one kept)
    });
}

void Grass::unload() {
  for (GrassChunk& ck : chunks) UnloadMesh(ck.mesh), ck.mesh = Mesh{};
}

void drawGrass(Grass& g, SceneSink& out, Vector3 eye, const Matrix& viewProj) {
  if (!gGrassOn) return;
  const Mesh& clump = grassClump(false);
  const Mesh& lite = grassClump(true);
  if (!clump.gpu || !lite.gpu) return;
  for (GrassChunk& ck : g.chunks) {
    if (!ck.mesh.gpu) continue;
    const float dx = std::max({ck.box.min.x - eye.x, 0.0f, eye.x - ck.box.max.x}),
                dz = std::max({ck.box.min.z - eye.z, 0.0f, eye.z - ck.box.max.z});
    if (dx * dx + dz * dz > kGrassReach * kGrassReach) continue;
    if (!boxInView(ck.box, viewProj, 1.0f)) continue;
    out.drawGrass(dx * dx + dz * dz < kGrassNear * kGrassNear ? clump : lite, ck.mesh);
  }
}

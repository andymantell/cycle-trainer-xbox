#include "grass.h"
#include "scenery.h"
#include "trail_wear.h"
#include "threads.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

#include "biome.h"
#include "material.h"
#include "noise.h"
#include "place.h"
#include "scene.h"

bool gGrassOn = true;
float gGrassReach = kGrassReach;
bool gFlowersOn = true;
bool gGrassNew = true;
bool gGrassCull = true;
bool gGrassFine = true;
bool gGrassFirst = true;
bool gGroundReadsEvery = false;
bool gGrassTone = true;

// From Xbox stills against Geograph photos (lower third, median hue/sat):
// the game's green swards sat at hue 65-75 deg (lime), sat 0.65-0.7;
// British pasture and woodland rides at 78-82, 0.6-0.7. The moor's
// purple moor grass came out an even gold (hue 48, sat 0.56) where the
// photos show grey-buff with greener runs (hue 34-70, sat 0.35-0.5).
Vector3 grassToneOf(BiomeId b) {
  switch (b) {
    case BiomeId::Autumn:
    case BiomeId::Spring:
    case BiomeId::Alpine:
    case BiomeId::Fjord:
    case BiomeId::Coast:
    case BiomeId::CoastPath: return {0.83f, 0.86f, 1.03f};
    case BiomeId::Moor: return {0.84f, 0.9f, 1.14f};
    default: return {1, 1, 1};
  }
}
// Round 2 (Andy 2026-12-22 15:31: "far too vivid lime"): Xbox stills of
// the coast against UK valley photos (realism/refs-far-cover, lower
// third, green pixels): the game's sward hue 75, sat 0.62, value 0.50,
// with 40% of it bright lime (hue 70-100, sat > 0.55, value > 0.45);
// the photos hue 69-76, sat 0.52-0.59, value 0.42-0.50, lime 0-2%.
// Darker (x 0.92), a little less green, and greyed towards its own
// brightness by grassSatOf, the stills come out hue 72, sat 0.49,
// value 0.45, lime 1%.
float grassSatOf(BiomeId b) {
  switch (b) {
    case BiomeId::Autumn:
    case BiomeId::Spring:
    case BiomeId::Alpine:
    case BiomeId::Fjord:
    case BiomeId::Coast:
    case BiomeId::CoastPath: return 0.8f;
    case BiomeId::Moor: return 0.9f;
    default: return 1.0f;
  }
}
float gGrassUnder = kGrassUnder, gGrassSheen = kGrassSheen;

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

// The sward's patch (gGrassNew): what one instance draws in place of the
// tuft above. From the reference photos (project files grass/refs: purple
// moor grass, a hay meadow's edge): a grass leaf is a few millimetres wide
// and there are hundreds to the square metre, most arching over, a fifth
// of them bent right over or lying; among them stand thin stems half as
// tall again with a seed head each, and dead straw-pale leaves from last
// year. So: 160 thin leaves spread over the whole patch (it overlaps its
// neighbours, the cover unbroken), part of them gathered in five tufts,
// each leaf an arc whose slope grows to its tip; and 8 stems with heads,
// shown or not by the instance (how far that spot has gone to seed).
// Each vertex carries (grass2_vs.hlsl):
//   pos   the leaf's foot, x and z (metres, in a patch of width 1), and y,
//         how high this point is, of the instance's height
//   nrm   x, z: across the leaf to this edge, half its width (metres);
//         y: how far out it has arched here, of the instance's height
//   col   r, g: the way it arches, its flat face towards it (x, z as 0..1
//         for -1..1); a: its dry rank (a leaf is dead where the instance's
//         thatch is over it)
//   mat   its slope from upright here (0..255 for 0..2.4 radians)
//   uv    x: how far along it (0..1); y: its kind (0 leaf, 3 stem, 4 seed
//         head, 5 one of the finer leaves close by) + its rank (0..0.99): a level's mesh holds the leaves
//         ranked under its share, and the shader thins them by rank
constexpr int kSwardBlades = 240, kSwardStems = 10, kFineBlades = 640;

float swardCap(int lod) { return lod <= 0 ? 1.0f : lod == 1 ? kSwardLite : kSwardFarKeep; }

// lod: how its leaves are made; cap: the share of them it holds; broad: how
// much wider its one-triangle leaves are (levelSoup). finer: the finer leaves
// close by instead, and no stems.
Soup swardSoup(int lod, float cap, float broad = 1, bool finer = false) {
  Soup s;
  auto r = [finer](int i, int k) { return hash01(i, k, finer ? 6131 : 4273); };
  struct V {
    Vector3 p;     // foot x, height, foot z
    Vector3 n;     // side x, arch, side z
    float t;
    unsigned char slope;
  };
  struct Arc {
    float bx, bz, len, th0, th1;
    Vector3 side;  // unit, across
    // Where the leaf is at t along it: height and arch (of the instance's height), and its slope.
    void at(float t, float* up, float* out, float* th) const {
      float u = 0, o = 0, a = th0;
      const int steps = 24;
      for (int k = 0; k < steps; k++) {
        const float tm = t * (float(k) + 0.5f) / steps;
        a = th0 + (th1 - th0) * std::pow(tm, 1.6f);
        u += std::cos(a) * len * t / steps, o += std::sin(a) * len * t / steps;
      }
      *up = u, *out = o, *th = th0 + (th1 - th0) * std::pow(t, 1.6f);
    }
    V v(float t, float half) const {
      float up, out, th;
      at(t, &up, &out, &th);
      return {{bx, up, bz}, {side.x * half, out, side.z * half}, t, (unsigned char)std::clamp(std::lround(th / 2.4f * 255), 0L, 255L)};
    }
  };
  auto put = [&](const V& v, Vector3 fdir, float dryRank, float kindRank) {
    s.pos.push_back(v.p);
    s.nrm.push_back(v.n);
    s.col.push_back({(unsigned char)std::lround((fdir.x * 0.5f + 0.5f) * 255), (unsigned char)std::lround((fdir.z * 0.5f + 0.5f) * 255), 255,
                     (unsigned char)std::lround(dryRank * 255)});
    s.mat.push_back(v.slope);
    s.uv.push_back({v.t, kindRank});
  };
  // Where a leaf or a stem stands: in one of the five tufts, or anywhere.
  auto foot = [&](int i, float inTuft, float* x, float* z) {
    const float a = r(i, 2) * 6.2831853f;
    if (r(i, 0) < inTuft) {
      const int tuft = std::min(int(r(i, 1) * 5), 4);
      const float ca = float(tuft) * 2.39996f + 0.7f, cr = 0.3f * std::sqrt((float(tuft) + 0.5f) / 5);
      const float d = 0.1f * r(i, 3);
      *x = cr * std::cos(ca) + d * std::cos(a), *z = cr * std::sin(ca) + d * std::sin(a);
    } else {
      const float d = (finer ? 0.55f : 0.42f) * std::sqrt(r(i, 3));  // (the finer ones out over the gaps between the clumps)
      *x = d * std::cos(a), *z = d * std::sin(a);
    }
  };
  const int blades = finer ? kFineBlades : kSwardBlades;
  for (int b = 0; b < blades; b++) {
    const float rank = (float(b) + 0.5f) / float(blades);
    if (rank > cap) continue;
    Arc arc;
    // (The finer ones stand anywhere, not in the tufts, half of
    // them under the others' height.)
    foot(b, finer ? 0.2f : 0.55f, &arc.bx, &arc.bz);
    const bool low = finer && r(b, 11) < 0.5f;
    arc.len = !finer ? 0.5f + 0.5f * r(b, 4) : low ? 0.3f + 0.35f * r(b, 4) : 0.65f + 0.45f * r(b, 4);
    // Half width at the foot: a leaf 10 to 16 mm across (a little over life
    // size: they must cover), a finer one 6 to 9.
    const float w = finer ? 0.003f + 0.0015f * r(b, 5) : 0.005f + 0.003f * r(b, 5);
    const float face = r(b, 6) * 6.2831853f;
    const Vector3 fdir{std::cos(face), 0, std::sin(face)};
    arc.side = {-fdir.z, 0, fdir.x};
    const bool over = r(b, 7) < 0.22f;  // bent right over, its tip hanging
    arc.th0 = 0.05f + 0.3f * r(b, 8);
    arc.th1 = over ? 1.5f + 0.7f * r(b, 9) : 0.35f + 0.85f * r(b, 9);
    const float dryRank = r(b, 10);
    const float kr = (finer ? 5.0f : 0.0f) + rank * 0.99f;
    const V tip = arc.v(1, 0);
    V L[3], R[3];
    const float ts0[3] = {0, 0.38f, 0.72f}, ts1[2] = {0, 0.5f};
    // (Close to, a leaf bent right over takes three steps and its tip to
    // look like an arc, the rest two; from 9 m, where a leaf is a pixel or
    // two wide, only the bent-over ones two, the rest one triangle, foot to
    // tip: most of the meadow's patches are this level.)
    // (Of the finer ones the low ones are a triangle anywhere.)
    const bool fine = lod == 0 && over && !finer;
    const int levels = fine ? 3 : low ? 1 : (lod == 0 || (lod == 1 && over)) ? 2 : 1;
    auto half = [&](float t) { return w * (levels == 1 && !low ? broad : 1.0f) * (1 - std::pow(t, 1.8f)); };
    for (int k = 0; k < levels; k++) {
      const float t = fine ? ts0[k] : levels == 2 ? ts1[k] : 0.0f;
      L[k] = arc.v(t, -half(t)), R[k] = arc.v(t, half(t));
    }
    for (int k = 0; k + 1 < levels; k++)
      for (const V* v : std::initializer_list<const V*>{&L[k], &R[k], &L[k + 1], &R[k], &R[k + 1], &L[k + 1]}) put(*v, fdir, dryRank, kr);
    for (const V* v : std::initializer_list<const V*>{&L[levels - 1], &R[levels - 1], &tip}) put(*v, fdir, dryRank, kr);
  }
  for (int k = 0; k < (finer ? 0 : kSwardStems); k++) {
    const float rank = (float(k) + 0.5f) / kSwardStems;
    if (lod > 0 && rank > swardCap(lod) + 0.07f) continue;
    const int i = 100 + k;
    Arc arc;
    foot(i, 0.8f, &arc.bx, &arc.bz);
    arc.len = 1.15f + 0.45f * r(i, 4);
    const float face = r(i, 6) * 6.2831853f;
    const Vector3 fdir{std::cos(face), 0, std::sin(face)};
    arc.side = {-fdir.z, 0, fdir.x};
    arc.th0 = 0.03f + 0.1f * r(i, 8), arc.th1 = arc.th0 + 0.3f * r(i, 9);
    const float sw = 0.0016f, hw = 0.006f + 0.004f * r(i, 5);
    const float neck = 0.78f + 0.06f * r(i, 7);  // where the head starts
    const float kStalk = 3 + rank * 0.99f, kHead = 4 + rank * 0.99f;
    const V l0 = arc.v(0, -sw), r0 = arc.v(0, sw), l1 = arc.v(neck, -sw * 0.6f), r1 = arc.v(neck, sw * 0.6f), c1 = arc.v(neck, 0);
    if (lod >= 2) {
      for (const V* v : std::initializer_list<const V*>{&l0, &r0, &c1}) put(*v, fdir, 1, kStalk);
    } else {
      for (const V* v : std::initializer_list<const V*>{&l0, &r0, &l1, &r0, &r1, &l1}) put(*v, fdir, 1, kStalk);
    }
    const float mid = neck + (1 - neck) * 0.4f;
    const V hl = arc.v(mid, -hw), hr = arc.v(mid, hw), top = arc.v(1, 0);
    for (const V* v : std::initializer_list<const V*>{&c1, &hl, &hr, &hl, &hr, &top}) put(*v, fdir, 1, kHead);
  }
  return s;
}

std::mutex gSwardM;
Mesh gSward[kSwardMeshes]{};
bool gSwardSent = false;

// Which of the levels (kSwardLevels) a square's level is.
int levelOfLod(int lod) { return lod <= 0 ? 0 : lod == 1 ? kSwardLiteLevel : kSwardFarLevel; }

Soup levelSoup(int level) {
  const int fine = level - kSwardLevels;
  if (fine >= 0) return swardSoup(fine > 0 ? 1 : 0, fine == 0 ? 1.0f : fineShare(kFineEnds[fine - 1]), 1.21f, true);  // (1.21: below)
  const int lod = level < kSwardLiteLevel ? 0 : level < kSwardFarLevel ? 1 : 2;
  // A leaf of one triangle, straight from foot to tip, covers a fifth less
  // than the same leaf in two steps: where the two meet (kSwardNear) it is
  // that much the wider, less and less out to the far level, so that the
  // cover doesn't thin at a ring round the rider.
  const float broad = lod == 1 ? 1.21f - 0.07f * float(level - kSwardLiteLevel) : 1.0f;
  return swardSoup(lod, level == 0 ? 1.0f : swardShare(kSwardEnds[level - 1]), broad);
}

}  // namespace

float swardShare(float d) {
  auto sat = [](float x) { return std::clamp(x, 0.0f, 1.0f); };
  return d < kSwardNear ? 1 + (kSwardLite - 1) * sat((d - 4) / (kSwardNear - 4))
                        : kSwardLite + (kSwardFarKeep - kSwardLite) * sat((d - kSwardNear) / (kSwardFar - kSwardNear));
}

float fineShare(float d) { return std::clamp((kFineEnds[kFineLevels - 1] - d) / (kFineEnds[kFineLevels - 1] - kFineFull), 0.0f, 1.0f); }

int grassSwardTriangles(int lod) {
  return grassLevelTriangles(levelOfLod(lod));
}

int grassLevelTriangles(int level) {
  static const std::vector<int> n = [] {
    std::vector<int> t;
    for (int k = 0; k < kSwardMeshes; k++) t.push_back(int(levelSoup(k).pos.size() / 3));
    return t;
  }();
  return n[size_t(std::clamp(level, 0, kSwardMeshes - 1))];
}

const Mesh* grassSwardLevels() {
  grassSward(0);
  return gSward;
}

const Mesh& grassSward(int lod) {
  std::lock_guard<std::mutex> l(gSwardM);
  if (!gSwardSent) {
    gSwardSent = true;
    for (int k = 0; k < kSwardMeshes; k++) gSward[k] = levelSoup(k).uploadData();  // (its mat: blade slopes)
  }
  return gSward[levelOfLod(lod)];
}

namespace {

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
  float seeds = 0.3f;       // 0..1: how far it has gone to seed (stems with heads standing over the leaves; the sward)
  // Short turf (a few centimetres: grazed, trodden or thin) wherever the
  // long grass doesn't stand on grassy ground, so none of it is a bare
  // photo of a lawn: how much of that ground has it (0: the gaps stay
  // bare, as between a desert's bunches). -1: by how thick the biome's
  // grass is (most of it where want is 0.75 and over, none otherwise).
  float turf = -1;
  float turfTall = 1;       // the turf's height, of a grazed lawn's 5 to 10 cm (rough grazing is twice that)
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
      g.want = 1, g.hMin = 0.26f, g.hMax = 0.52f, g.seeds = b == BiomeId::Spring ? 0.12f : 0.5f;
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
      g.want = 0.9f, g.hMin = 0.2f, g.hMax = 0.45f, g.tussock = 0.35f, g.dry = 0.1f, g.turfTall = 1.5f;
      g.flowers = 0.05f, g.nPal = 2, g.pal[0] = hexc(0xeeeee6), g.pal[1] = hexc(0xe2c43a);
      break;
    case BiomeId::Moor:
      // Purple moor grass and rushes: knee-high tussocks, straw-pale.
      g.want = 0.95f, g.hMin = 0.32f, g.hMax = 0.62f, g.tussock = 0.8f, g.dry = 0.55f, g.seeds = 0.6f, g.turfTall = 1.9f;
      break;
    case BiomeId::Coast:
    case BiomeId::CoastPath:
      // Wind-cut cliff-top turf: short, with thrift, sea campion and
      // bird's-foot trefoil in it.
      g.want = 0.95f, g.hMin = 0.12f, g.hMax = 0.32f, g.tussock = 0.2f, g.dry = 0.15f, g.seeds = 0.2f;
      g.flowers = 0.12f, g.nPal = 3, g.pal[0] = hexc(0xe48aae), g.pal[1] = hexc(0xf2f0e8), g.pal[2] = hexc(0xe8b42a);
      break;
    case BiomeId::Tuscany:
      // Field margins and pasture going over in the heat; poppies.
      g.want = 0.85f, g.hMin = 0.25f, g.hMax = 0.55f, g.dry = 0.4f, g.seeds = 0.6f;
      g.flowers = 0.1f, g.nPal = 2, g.pal[0] = hexc(0xd8281e), g.pal[1] = hexc(0xf2f0e8);
      break;
    case BiomeId::Sakura:
      g.want = 0.8f, g.hMin = 0.15f, g.hMax = 0.35f, g.seeds = 0.1f;
      break;
    case BiomeId::Savanna:
      // Red oat grass in the dry season: waist-high, tawny, in tufts.
      g.want = 0.9f, g.hMin = 0.4f, g.hMax = 0.85f, g.tussock = 0.5f, g.dry = 0.35f, g.onGround = true, g.seeds = 0.8f, g.turf = 0.5f, g.turfTall = 1.6f;
      break;
    case BiomeId::Canyon:
      // The Colorado Plateau's desert grasses (galleta, Indian ricegrass):
      // pale, wiry bunches a stride or more apart on the stony soil, a few
      // globemallow and desert marigold among them.
      g.want = 0.16f, g.hMin = 0.22f, g.hMax = 0.48f, g.tussock = 1, g.onGround = true, g.own = hexc(0xbfae84), g.seeds = 0.7f;
      g.flowers = 0.05f, g.nPal = 2, g.pal[0] = hexc(0xe0682a), g.pal[1] = hexc(0xe8c832);
      break;
    case BiomeId::Provence:
      // Dry grass of the garrigue between the fields (the rows stay bare
      // earth), going over in July; poppies, broom-yellow, wild carrot.
      g.want = 0.6f, g.hMin = 0.2f, g.hMax = 0.45f, g.tussock = 0.45f, g.dry = 0.5f, g.onGround = true, g.seeds = 0.6f, g.turf = 0.3f;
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
      g.want = 0.8f, g.hMin = 0.16f, g.hMax = 0.4f, g.tussock = 0.55f, g.dry = 0.6f, g.green = 0.93f, g.seeds = 0.5f, g.turf = 0.3f;  // (grey, not a lawn: CI stills read too green)
      g.flowers = 0.04f, g.nPal = 2, g.pal[0] = hexc(0xe8c834), g.pal[1] = hexc(0xb8a8d8);
      break;
    case BiomeId::Winter:
      // Dead grass and sedge stalks standing through the snow by the trail.
      g.want = 0.03f, g.hMin = 0.12f, g.hMax = 0.32f, g.tussock = 1, g.onSnow = true, g.own = hexc(0xa48c62), g.seeds = 0.6f;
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

constexpr int kPetals = 6;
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
    if (!lite) {
      // Close to: a real flower. Six petals round a small eye, the head
      // tipped a little one way (to the light) and its petals lifted into
      // a shallow cup, each petal a kite of two triangles. The eye carries
      // 255 in its dry rank: the shader makes it the yellow of a daisy's.
      auto putHead = [&](Vector3 p, Vector3 n, float light, unsigned char eye) {
        put(p, n, 1, light, 2 + seed);
        s.col.back().a = eye;
      };
      const float tip = r(b, 7) * 6.2831853f, tilt = 0.6f + 0.6f * r(b, 8);  // which way the head tips, how far (of its radius, as height)
      const float R = hr * 1.5f, eyeR = hr * 0.3f, cup = 0.02f + 0.02f * r(b, 9);
      auto ring = [&](float ang, float rad, float lift) {
        // (Out from the head's centre by "side", as a blade's width; its height by the tip and the cup.)
        const float yy = h + (lift + tilt * rad * std::cos(ang - tip)) / 0.3f;  // (a flower stands about 0.3 m: the height is a fraction of it)
        return std::pair<Vector3, Vector3>{Vector3{tx, yy, tz}, Vector3{std::cos(ang) * rad, 0, std::sin(ang) * rad}};
      };
      const float a00 = r(b, 11) * 6.2831853f;
      for (int k = 0; k < kPetals; k++) {
        const float am = a00 + 6.2831853f * (float(k) + 0.1f * (r(b, 20 + k) - 0.5f)) / kPetals, half = 0.8f * 3.14159265f / kPetals;
        const float len = R * (0.85f + 0.3f * r(b, 30 + k));
        const auto c0 = ring(am, eyeR * 0.6f, 0), l = ring(am - half, len * 0.6f, cup * 0.7f), rr = ring(am + half, len * 0.6f, cup * 0.7f), t = ring(am, len, cup);
        const float lt = 0.75f + 0.25f * r(b, 40 + k);
        putHead(c0.first, c0.second, lt * 0.8f, 20), putHead(t.first, t.second, lt, 20), putHead(l.first, l.second, lt * 0.9f, 20);
        putHead(c0.first, c0.second, lt * 0.8f, 20), putHead(rr.first, rr.second, lt * 0.9f, 20), putHead(t.first, t.second, lt, 20);
      }
      for (int k = 0; k < 4; k++) {
        const auto c0 = ring(0, 0, 0.004f), e0 = ring(1.5707963f * float(k), eyeR, 0.002f), e1 = ring(1.5707963f * float(k + 1), eyeR, 0.002f);
        putHead(c0.first, c0.second, 1, 255), putHead(e1.first, e1.second, 0.85f, 255), putHead(e0.first, e0.second, 0.85f, 255);
      }
      continue;
    }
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

int flowerClumpVertices() { return kStalks * (3 + 6 * kPetals + 12); }

// Each instance (the GPU's second vertex stream; grass_vs.hlsl):
//   pos  where the clump stands (on the land)
//   nrm  x: its turn (radians), y: its height (metres), z: its width (of 1)
//   col  its colour (sRGB) in rgb; a: its rank, 0..1, the order in which
//        clumps thin out with distance (a random number)
//   uv   the land's normal there, x and z (its y follows)
Grass buildGrass(const Course& c, const Road& road, const Terrain& t, const std::vector<Vector4>& scatter,
                 const std::function<bool(float, float)>& keepOff, const std::function<float(float, float)>& lineDist) {
  Grass g;
  const Biome& B = biome(c.biome);
  const GrassLook L = lookOf(B.id);
  const Vector3 tone = grassToneOf(B.id);
  const float toneSat = grassSatOf(B.id);
  if (L.want <= 0) return g;
  const bool trail = c.bike == Bike::Mtb;
  const float hw = road.width / 2;
  const uint32_t seed = c.seed + 977;
  // The trail's shape (trail_wear.h) and which side of its centre line a
  // point is (its second lines split off one side at a time).
  const TrailShape shape = trailShapeOf(B.light.ground.trailWidth, B.light.ground.trailSwell, B.light.ground.trailBraid);
  auto signedOff = [&](float x, float z, float rd) {
    if (road.pts.empty()) return rd;
    const long k = std::clamp(std::lround(t.roadSAt(x, z) + road.lead), 0L, long(road.pts.size()) - 1);
    const RoadPoint& rp = road.pts[size_t(k)];
    const float side = (x - rp.pos.x) * rp.right.x + (z - rp.pos.z) * rp.right.z;
    return side < 0 ? -rd : rd;
  };

  // The rocks and plants, by 4 m square, so the grass can keep out from under them.
  std::map<std::pair<int, int>, std::vector<Vector4>> near;
  for (const Vector4& sc : scatter) {
    const float r = std::min(sc.z * 0.6f, 1.6f);
    if (r < 0.15f) continue;
    near[{int(std::floor(sc.x / 4)), int(std::floor(sc.y / 4))}].push_back({sc.x, sc.y, r, 0});
  }
  // skirt: 0..1, how close to the foot of one of them (1 at its edge, 0 from
  // half a metre off): where nothing grazes or treads, round a boulder or a
  // bush, the grass stands long and goes to seed.
  auto underSomething = [&](float x, float z, float* skirt) {
    const int ix = int(std::floor(x / 4)), iz = int(std::floor(z / 4));
    *skirt = 0;
    for (int dz = -1; dz <= 1; dz++)
      for (int dx = -1; dx <= 1; dx++) {
        auto it = near.find({ix + dx, iz + dz});
        if (it == near.end()) continue;
        for (const Vector4& q : it->second) {
          const float d = std::sqrt((x - q.x) * (x - q.x) + (z - q.y) * (z - q.y));
          if (d < q.z) return true;
          if (q.z > 0.3f) *skirt = std::max(*skirt, 1 - (d - q.z) / 0.55f);
        }
      }
    return false;
  };

  std::map<std::pair<int, int>, size_t> chunkOf, flowerOf;
  // Sparse tufts (desert, snow) in squares three times as wide: a square's
  // draw costs about the same however few clumps it holds.
  const float chunk = L.want < 0.2f ? 3 * kGrassChunk : kGrassChunk;
  auto put = [&](std::vector<GrassChunk>& list, std::map<std::pair<int, int>, size_t>& of, float x, float y, float z, Vector3 shape, Color col,
                 Vector3 n, uint8_t more) {
    auto key = std::make_pair(int(std::floor(x / chunk)), int(std::floor(z / chunk)));
    auto it = of.find(key);
    if (it == of.end()) {
      it = of.emplace(key, list.size()).first;
      list.emplace_back();
      list.back().box = {{x, y, z}, {x, y, z}};
    }
    GrassChunk& ck = list[it->second];
    ck.inst.pos.push_back({x, y - std::min(0.03f, 0.2f * shape.y), z});  // (a little into the ground; short turf hardly)
    ck.inst.nrm.push_back(shape);
    ck.inst.col.push_back(col);
    ck.inst.uv.push_back({n.x, n.z});
    ck.inst.mat.push_back(more);
    ck.box.min = Vector3Min(ck.box.min, {x - 0.5f, y, z - 0.5f});
    ck.box.max = Vector3Max(ck.box.max, {x + 0.5f, y + shape.y * 1.6f, z + 0.5f});  // (a stem and its head stand over the leaves)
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
    uint8_t more;  // the sward's: how far gone to seed (high four bits), how much dead thatch (low)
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
          float rd = t.roadDistAt(x, z);
          if (rd > kGrassBand) continue;
          // (Beside a trail, exactly: the land's own figure is read off its
          // grid, five metres a cell, and by the line it is up to a couple of
          // metres too much, so grass stood on the line in places.)
          if (trail && lineDist && rd < t.cell() + 2.5f) rd = lineDist(x, z);
          // (Further out from the line, half as many patches, each wider:
          // seen from 20 m and more the cover reads the same.)
          const float keep = 1.0f - 0.5f * smooth01(kGrassDenseBand - 4, kGrassDenseBand + 4, rd);
          if (hash01(gx, gz, seed + 40) > keep) continue;
          const float spread = 1.0f / std::sqrt(keep);
          // Off the road and its verge; on a trail, off the worn line, and
          // trodden short beside it.
          if (!trail && rd < hw + 0.5f) continue;
          // (And off the mud, trodden out wide either side of the line, and
          // short where riders have pushed round its edges: mud.h.)
          const float mudHere = trail && rd < 2 ? t.mudAt(t.roadSAt(x, z)) : 0.0f;
          bool turfOnly = false;
          float cover = 1;  // how much of this ground is grass of any length (not a wood's litter, heather, a crop)
          if (trail) {
            // Not cut off along a line (Andy, 2026-12-08: the trail looked
            // "drawn or cut into the terrain"): the grass starts a ragged
            // distance off the worn line and thins in over half a metre,
            // a clump here and there close in. (keepOff measures the worn
            // line exactly.)
            // (Since 2026-12-16 the worn line is drawn per pixel by
            // trail_wear.h trailBare: no leaves where it is bare earth.)
            if (trailBare(signedOff(x, z, rd), x, z, mudHere, 0, shape) > 0.3f) continue;
            const float edge = 0.3f + 0.1f * noise2(x * 1.3f, z * 1.3f, seed + 21) + 0.45f * mudHere;
            if (rd < edge) continue;
            // The trodden-short verge: its width wanders a lot along the
            // trail (a few hands here, a stride and more there), so its
            // outer edge against the long grass is no line either.
            const float verge = 0.15f + 1.2f * smooth01(-0.3f, 0.35f, fbm(x * 0.35f, z * 0.35f, seed + 23, 2));
            const float thin = smooth01(edge, edge + verge, rd);
            if (hash01(gx, gz, seed + 22) > 0.2f + 0.8f * thin) turfOnly = true;  // (worn short along the line's edge)
          }
          uint8_t m = 0;
          Color ground = t.groundAt(x, z, &m);
          if (m != mat(Material::Grass) && !(L.onGround && m == mat(Material::Ground)) && !(L.onSand && m == mat(Material::Sand)) &&
              !(L.onSnow && m == mat(Material::Snow)))
            continue;  // (not rock, earth, tarmac, or what the biome keeps bare)
          if (L.greenOnly && !(ground.g > ground.r + 12 && ground.g > 70)) continue;
          float y = t.surfaceAt(x, z);
          if (y < t.waterY + 0.9f || t.riverAt(x, z) > 0.3f || t.gullyAt(x, z) > 0.45f || t.channelAt(x, z) > 0.2f) continue;
          // On what is drawn there: a trail's ribbon and its earthworks lie a
          // finger over the land, and short turf stood under them, so either
          // side of the line looked bald.
          if (trail && gTrailNew && !B.snowy) {
            const float ribbon = trailReach(shape) + kTrailWearWet * mudHere + 0.1f;
            y += kTrailFlush * std::max(1 - smooth01(ribbon, ribbon + 0.15f, rd), smooth01(0.0f, 0.03f, t.earthAt(x, z)));
          }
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
            cover *= 1 - smooth01(0.15f, 0.55f, wood);
            tall *= 1 - 0.35f * wood;
            // (Under a drift of bracken, next to none; and the turf between them sheep-bitten.)
            if (c.surveyed()) {
              const float fern = brackenAt(c, x, z);
              want *= 1 - 0.85f * fern, cover *= 1 - 0.85f * fern;
              if (c.place->land->heath.covers(x + c.placeX, z + c.placeZ)) tall *= 1 - 0.5f * c.place->land->heath.at(x + c.placeX, z + c.placeZ);
            }
          }
          if (B.id == BiomeId::Alpine && y < t.treeLine + 20) {
            // (terrain.cpp's spruce woods: a dark floor of needles and moss.)
            float wood = smooth01(0.3f, 0.65f, smooth01(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, c.seed + 103, 3)));
            wood *= 1 - smooth01(t.treeLine - 40, t.treeLine + 20, y);
            want *= 1 - smooth01(0.2f, 0.6f, wood);
            cover *= 1 - smooth01(0.2f, 0.6f, wood);
          }
          if (B.id == BiomeId::Alpine && y > t.treeLine) tall *= 0.65f;  // (turf above the trees, grazed and wind-cut)
          if (B.heath) {
            // (terrain.cpp's heather patches: heather there, not grass.)
            const float hp = fbm(x * 0.03f, z * 0.03f, c.seed + 45, 2);
            const float heather = 0.75f * smooth01(0.05f, 0.35f, std::fabs(hp)) * (B.id == BiomeId::Moor ? 1.0f : 0.5f);
            want *= 1 - heather;
            cover *= 1 - 0.35f * heather;  // (short grass still grows between the bushes)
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
          if (trail) {
            const float run = 0.8f * smooth01(-0.3f, 0.35f, fbm(x * 0.21f, z * 0.21f, seed + 24, 2));  // (how far out it stays short, wandering)
            tall *= 0.45f + 0.55f * smooth01(0.25f + 0.5f * mudHere, 0.7f + run + 0.6f * mudHere, rd);
          }
          // Where the road runs through woods the trees close in over it
          // (scenery.cpp): shade, leaves and roots, not a meadow.
          if (rd < 120) {
            const float woods = t.form.weight(Setting::Woods, t.roadSAt(x, z));
            want *= 1 - 0.9f * woods;
            cover *= 1 - 0.9f * woods;
          }
          want *= L.want;
          // Lush by water: along a lake's or the sea's edge, a stream's or a
          // gully's banks, the grass is thicker and half as tall again.
          const float wet = std::max({1 - smooth01(0.9f, 2.6f, y - t.waterY), smooth01(0.03f, 0.25f, t.riverAt(x, z)),
                                      smooth01(0.08f, 0.4f, t.gullyAt(x, z)), smooth01(0.02f, 0.18f, t.channelAt(x, z))});
          want = std::min(1.0f, want * (1 + 0.5f * wet));
          tall *= 1 + 0.45f * wet;
          if (r > want || turfOnly) {
            const float turf = L.turf >= 0 ? L.turf : L.want >= 0.75f ? 0.92f : 0.0f;
            if (hash01(gx, gz, seed + 33) > turf * cover) continue;
            turfOnly = true;
          }
          float skirt = 0;
          if (underSomething(x, z, &skirt) || (keepOff && keepOff(x, z))) continue;
          // (Long round a boulder's foot, where nothing grazes or treads; not on a trail's own edge.)
          skirt = std::clamp(skirt, 0.0f, 1.0f) * (trail ? smooth01(0.6f, 1.6f, rd) : 1.0f);
          tall *= 1 + 0.5f * skirt;

          const float k = hash01(gx, gz, seed + 5);
          float H = (L.hMin + (L.hMax - L.hMin) * k) * tall;
          H = std::min(H, L.hMax * 1.6f);
          // (Turf: a few centimetres, a little longer where it's wet.)
          if (turfOnly || H < 0.07f) H = (0.05f + 0.05f * k) * L.turfTall * (1 + 0.5f * wet), turfOnly = true;
          // The land's own colour, a little lighter and varied clump to
          // clump (so the meadow meets the bare texture past the reach
          // unseen), gone over towards straw where the biome is dry.
          // (Not one colour: it greens and bleaches in drifts a few strides
          // across, as the soil's damp and depth change, and clump by clump.)
          const float hueDrift = smooth01(-0.35f, 0.35f, fbm(x * 0.09f, z * 0.09f, seed + 34, 2));
          const float v = (0.86f + 0.14f * hash01(gx, gz, seed + 6)) * (0.9f + 0.2f * smooth01(-0.3f, 0.3f, fbm(x * 0.05f, z * 0.05f, seed + 35, 2)));
          const float dry = std::clamp((L.dry + 0.08f) * (0.15f + 1.25f * hueDrift + 0.5f * hash01(gx, gz, seed + 11)) - 0.3f * wet, 0.0f, 1.0f);
          if (L.own.a > 0) ground = L.own;  // (snow and sand aren't the grass's colour)
          const float luma = 0.3f * ground.r + 0.55f * ground.g + 0.15f * ground.b;
          auto ch = [&](unsigned char c0, float mul, float strawMul) {
            const float straw = luma * strawMul;
            return (unsigned char)std::clamp(std::lround((float(c0) + (straw - float(c0)) * dry) * v * mul), 0L, 255L);
          };
          Color col{ch(ground.r, 1.04f, 1.12f), ch(ground.g, 1.04f * L.green, 1.02f), ch(ground.b, 0.95f, 0.72f), (unsigned char)std::lround(hash01(gx, gz, seed + 7) * 255)};
          if (gGrassTone && L.own.a == 0) {
            auto by = [](unsigned char c, float k) { return (unsigned char)std::clamp(std::lround(float(c) * k), 0L, 255L); };
            // (Greyed towards its own brightness first: grassSatOf.)
            const float y = 0.2126f * col.r + 0.7152f * col.g + 0.0722f * col.b;
            auto grey = [&](unsigned char c) { return (unsigned char)std::clamp(std::lround(y + (float(c) - y) * toneSat), 0L, 255L); };
            col.r = grey(col.r), col.g = grey(col.g), col.b = grey(col.b);
            col.r = by(col.r, tone.x), col.g = by(col.g, tone.y), col.b = by(col.b, tone.z);
          }
          // Gone to seed in drifts (and round the boulders, and not where
          // it's trodden or grazed short); last year's dead leaves in
          // patches of their own, more of them where the biome is dry.
          const float trod = trail ? smooth01(0.7f, 2.2f, rd) : smooth01(hw + 0.6f, hw + 2.0f, rd);
          const float seedDrift = smooth01(-0.25f, 0.35f, fbm(x * 0.06f, z * 0.06f, seed + 31, 2));
          const float seeds = turfOnly ? 0.0f : std::clamp((L.seeds * (0.25f + 0.95f * seedDrift) + 0.5f * skirt) * trod * smooth01(0.5f, 0.8f, tall), 0.0f, 1.0f);
          const float thatchDrift = smooth01(-0.2f, 0.4f, fbm(x * 0.11f, z * 0.11f, seed + 32, 2));
          const float thatch = std::clamp(0.08f + L.dry * 0.5f + (0.22f + 0.4f * L.dry) * thatchDrift - 0.25f * wet, 0.0f, 1.0f);
          const uint8_t more = uint8_t((int(std::lround(seeds * 15)) << 4) | int(std::lround(thatch * 15)));
          out.push_back({false, x, y, z, {hash01(gx, gz, seed + 8) * 6.2831853f, H, (0.85f + 0.35f * hash01(gx, gz, seed + 9)) * spread}, col, n, more});

          // Wild flowers, in drifts, standing just above the grass.
          if (L.flowers > 0 && L.nPal > 0 && rd > 0.8f) {
            const float drift = smooth01(0.0f, 0.5f, fbm(x * 0.05f, z * 0.05f, seed + 20, 2));
            const float fr = hash01(gx, gz, seed + 21);
            if (fr < L.flowers * (0.15f + 0.85f * drift) * (step * step / (0.55f * 0.55f)) * spread * spread) {  // (as many to the square metre whatever the grid)
              // (One kind to a patch, a few metres across, as they seed.)
              const float kind = 0.5f + 0.5f * fbm(x * 0.18f, z * 0.18f, seed + 22 + uint32_t(gx & 1), 1);
              const Color fc = L.pal[std::clamp(int(kind * float(L.nPal)), 0, L.nPal - 1)];
              const float fv = 0.9f + 0.2f * hash01(gx, gz, seed + 23);
              Color c2{(unsigned char)std::clamp(std::lround(fc.r * fv), 0L, 255L), (unsigned char)std::clamp(std::lround(fc.g * fv), 0L, 255L),
                       (unsigned char)std::clamp(std::lround(fc.b * fv), 0L, 255L), (unsigned char)std::lround(hash01(gx, gz, seed + 24) * 255)};
              const float ox = (hash01(gx, gz, seed + 25) - 0.5f) * step * 0.6f, oz = (hash01(gx, gz, seed + 26) - 0.5f) * step * 0.6f;
              out.push_back({true, x + ox, y, z + oz, {hash01(gx, gz, seed + 27) * 6.2831853f, std::max(H * 1.05f, 0.14f) + 0.06f, 1.0f}, c2, n, 0});
            }
          }
        }
    }
  });
  for (const std::vector<Clump>& row : byRow)
    for (const Clump& k : row) {
      if (k.flower) {
        put(g.flowers, flowerOf, k.x, k.y, k.z, k.shape, k.col, k.n, k.more);
        g.flowerCount++;
      } else {
        put(g.chunks, chunkOf, k.x, k.y, k.z, k.shape, k.col, k.n, k.more);
        g.instances++;
      }
    }
  // Each square's clumps in order of rank (col.a), lowest first, so that
  // drawGrass can draw only the ones the distance keeps.
  for (GrassChunk& ck : g.chunks) {
    Soup& s = ck.inst;
    std::vector<int> ord(s.pos.size());
    for (size_t i = 0; i < ord.size(); i++) ord[i] = int(i);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return s.col[size_t(a)].a < s.col[size_t(b)].a; });
    Soup o;
    for (int i : ord) {
      o.pos.push_back(s.pos[size_t(i)]), o.nrm.push_back(s.nrm[size_t(i)]), o.col.push_back(s.col[size_t(i)]);
      o.uv.push_back(s.uv[size_t(i)]), o.mat.push_back(s.mat[size_t(i)]);
    }
    s = std::move(o);
  }
  return g;
}

void Grass::queueUpload(UploadQueue& q) {
  q.add(grassClumpVertices(), [] { grassClump(0); });
  q.add(grassSwardTriangles(0) * 3, [] { grassSward(0); });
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
  if (gGrassNew) {
    const Mesh &full = grassSward(0), &lite = grassSward(1), &far = grassSward(2);
    const Mesh* levels = grassSwardLevels();
    if (full.gpu && lite.gpu && far.gpu)
      for (GrassChunk& ck : g.chunks) {
        if (!ck.mesh.gpu) continue;
        const float dx = std::max({ck.box.min.x - eye.x, 0.0f, eye.x - ck.box.max.x}),
                    dz = std::max({ck.box.min.z - eye.z, 0.0f, eye.z - ck.box.max.z});
        const float d2 = dx * dx + dz * dz;
        if (d2 > gGrassReach * gGrassReach) continue;
        if (!boxInView(ck.box, viewProj, 1.0f)) continue;
        // (By the square's nearest point: grass2_vs thins the leaves by
        // each clump's own distance, never to more than the mesh holds.)
        // A square's clumps are in order of rank (buildGrass), and
        // grass2_vs sinks every clump whose rank is over the share the
        // distance keeps: so only the first that many are drawn at all.
        const float keep = std::clamp((gGrassReach - std::sqrt(d2)) / std::max(gGrassReach - 22.0f, 1.0f), 0.0f, 1.0f);
        const int n = std::min(ck.count, int(std::ceil(float(ck.count) * keep)) + 1);
        if (gGrassCull && out.drawSward(levels, kSwardMeshes, ck.mesh, n, std::sqrt(d2))) continue;
        out.drawGrass(d2 < kSwardNear * kSwardNear ? full : d2 < kSwardFar * kSwardFar ? lite : far, ck.mesh, n);
      }
  } else {
    each(g.chunks, grassClump(0), grassClump(1), grassClump(2), gGrassReach);
  }
  if (flowers && gFlowersOn && !g.flowers.empty()) each(g.flowers, flowerClump(false), flowerClump(true), flowerClump(true), gGrassReach);
}

#include "detail.h"
#include "geo_cull.h"
#include "leaf_sprays.h"
#include "lighting.h"
#include "patches.h"
#include "wind.h"

#include <algorithm>
#include <cmath>
#include <map>

bool gDetailOn = true;
bool gTreesNew = true;
bool gDetailBoulders = true;
bool gBoles = true;
int gShortShaders = kShortAll;
int gGroundCost = 0;
bool gRockMoss = true;
float gDetailReach = 1;
float gDetailNear = kDetailNear, gDetailLite = kDetailLite;
float gTreeSpray = kTreeSpray;
float gTreeShadowLevels = kTreeShadowLevels;

int Detail::kind(const std::string& part, bool sway, bool shadow, uint8_t material, float levelNear, float levelLite) {
  for (size_t i = 0; i < kinds.size(); i++)
    if (kinds[i].part == part && kinds[i].sway == sway && kinds[i].shadow == shadow && kinds[i].material == material &&
        kinds[i].levelNear == levelNear && kinds[i].levelLite == levelLite)
      return int(i);
  DetailKind k;
  k.part = part, k.sway = sway, k.shadow = shadow, k.material = material;
  k.levelNear = levelNear, k.levelLite = levelLite;
  this->levelLite = std::max(this->levelLite, levelLite);
  kinds.push_back(k);
  return int(kinds.size()) - 1;
}

// Each instance (the GPU's second vertex stream; detail_vs.hlsl):
//   pos  where its origin stands (on the land)
//   nrm  x: its turn (radians), y: its size, z: its lean (radians)
//   col  r: its brightness / 2; g: its rank, 0..1 (the order in which they
//        thin out with distance); b: its reach / 510 m (2 m steps); a: 0 for a
//        piece drawn whole whatever its distance (DetailPiece::whole), else 1
//   uv   the lean's axis, x and z (level: its y is 0)
void packDetail(const DetailPiece& p, Soup& into) {
  auto u8 = [](float v) { return (unsigned char)std::clamp(std::lround(v * 255), 0L, 255L); };
  into.pos.push_back(p.at);
  into.nrm.push_back({p.yaw, p.scale, p.tilt});
  into.col.push_back({u8(p.tint / 2), u8(p.rank), u8(std::min(p.reach, kDetailMaxReach) / kDetailMaxReach), (unsigned char)(p.whole ? 0 : 255)});
  into.uv.push_back({p.tiltAxis.x, p.tiltAxis.z});
}

Vector3 detailPoint(const DetailPiece& p, Vector3 v) {
  // As scenery.cpp's place(): scaled, then turned (MatrixRotateY)...
  const float c = std::cos(p.yaw), s = std::sin(p.yaw);
  Vector3 r{(c * v.x + s * v.z) * p.scale, v.y * p.scale, (-s * v.x + c * v.z) * p.scale};
  // ...then leant about the axis (MatrixRotate: Rodrigues), as settle() leans a rock.
  if (p.tilt != 0) {
    const Vector3 k = p.tiltAxis;
    const float ct = std::cos(p.tilt), st = std::sin(p.tilt);
    const Vector3 kxr = Vector3CrossProduct(k, r);
    const float kd = Vector3DotProduct(k, r);
    r = Vector3Add(Vector3Add(Vector3Scale(r, ct), Vector3Scale(kxr, st)), Vector3Scale(k, kd * (1 - ct)));
  }
  return Vector3Add(r, p.at);
}

void Detail::finish() {
  chunks.clear();
  blocks.clear();
  instances = long(pieces.size());
  if (pieces.empty()) return;
  // By square, then by model within it, in the order placed (so the same
  // stage packs the same way every time).
  struct Key {
    int cx, cz, kind;
    bool operator<(const Key& o) const { return cx != o.cx ? cx < o.cx : cz != o.cz ? cz < o.cz : kind < o.kind; }
  };
  std::map<Key, std::vector<int>> by;
  for (size_t i = 0; i < pieces.size(); i++) {
    const DetailPiece& p = pieces[i];
    by[{int(std::floor(p.at.x / kDetailChunk)), int(std::floor(p.at.z / kDetailChunk)), p.kind}].push_back(int(i));
  }
  // (Within each, by the small square, in the order placed within that.)
  auto subOf = [&](const DetailPiece& p, int cx, int cz) {
    const int sx = std::clamp(int((p.at.x - float(cx) * kDetailChunk) / kDetailSub), 0, kDetailSubs - 1);
    const int sz = std::clamp(int((p.at.z - float(cz) * kDetailChunk) / kDetailSub), 0, kDetailSubs - 1);
    return sz * kDetailSubs + sx;
  };
  for (auto& [key, list] : by)
    std::stable_sort(list.begin(), list.end(), [&](int a, int b) {
      return subOf(pieces[size_t(a)], key.cx, key.cz) < subOf(pieces[size_t(b)], key.cx, key.cz);
    });
  std::map<std::pair<int, int>, size_t> chunkOf;
  for (const auto& [key, list] : by) {
    auto ck = std::make_pair(key.cx, key.cz);
    auto it = chunkOf.find(ck);
    if (it == chunkOf.end()) {
      it = chunkOf.emplace(ck, chunks.size()).first;
      chunks.emplace_back();
      chunks.back().cx = key.cx, chunks.back().cz = key.cz;
      const Vector3 a = pieces[size_t(list[0])].at;
      chunks.back().box = {a, a};
    }
    DetailChunk& chunk = chunks[it->second];
    DetailRange r;
    r.kind = key.kind;
    r.count = int(list.size());
    {
      int at = 0;
      for (int s = 0; s < kDetailSubs * kDetailSubs; s++) {
        r.sub[s] = at;
        while (at < r.count && subOf(pieces[size_t(list[size_t(at)])], key.cx, key.cz) == s) at++;
      }
      r.sub[kDetailSubs * kDetailSubs] = r.count;
    }
    if (patchModel(kinds[size_t(key.kind)].part))
      for (int i : list) {
        const DetailPiece& p = pieces[size_t(i)];
        r.at.push_back({p.at.x, p.at.y, p.at.z, p.scale});
      }
    r.low = 1e9f, r.high = -1e9f;
    for (int i : list) {
      const DetailPiece& p = pieces[size_t(i)];
      r.reach = std::max(r.reach, p.reach);
      // (Room round each for its size: a branch is a metre or two long.)
      const float pad = 1.5f * p.scale + 0.5f;
      // (A tree: its own crown's reach and height, from the model.)
      const float wide = p.whole ? std::max(pad, partReach(kinds[size_t(p.kind)].part) * p.scale + 0.5f) : pad;
      const float high = p.whole ? std::max(pad, partSize(kinds[size_t(p.kind)].part) * p.scale + 0.5f) : pad;
      r.wide = std::max(r.wide, wide), r.low = std::min(r.low, p.at.y - pad), r.high = std::max(r.high, p.at.y + high);
      chunk.box.min = Vector3Min(chunk.box.min, {p.at.x - wide, p.at.y - pad, p.at.z - wide});
      chunk.box.max = Vector3Max(chunk.box.max, {p.at.x + wide, p.at.y + high, p.at.z + wide});
    }
    chunk.reach = std::max(chunk.reach, r.reach);
    chunk.ranges.push_back(r);
  }
  // Whole squares into blocks, a square's ranges one after another.
  for (DetailChunk& chunk : chunks) {
    int n = 0;
    for (const DetailRange& r : chunk.ranges) n += r.count;
    if (blocks.empty() || blocks.back().count + n > kDetailBlock) blocks.emplace_back();
    DetailBlock& b = blocks.back();
    const int bi = int(blocks.size()) - 1;
    for (DetailRange& r : chunk.ranges) {
      r.block = bi;
      r.first = b.count;
      b.count += r.count;
    }
  }
  // (Packed in the order the ranges were given out: square by square.)
  for (const auto& [key, l] : by) {
    const DetailChunk& chunk = chunks[chunkOf[{key.cx, key.cz}]];
    for (const DetailRange& r : chunk.ranges) {
      if (r.kind != key.kind) continue;
      DetailBlock& b = blocks[size_t(r.block)];
      // (A square's ranges are packed in the same order as `by` visits them.)
      for (int i : l) packDetail(pieces[size_t(i)], b.inst);
    }
  }
  pieces.clear();
  pieces.shrink_to_fit();
}

void Detail::queueUpload(UploadQueue& q) {
  for (DetailKind& k : kinds) {
    const Soup& full = part(k.part);
    q.add(long(full.pos.size()), [&k] {
      static const char* kSuffix[3] = {"", "_mid", "_far"};
      for (int lod = 0; lod < 3; lod++) {
        const std::string name = k.part + kSuffix[lod];
        if (lod > 0 && !hasPart(name)) {
          k.mesh[lod] = k.mesh[lod - 1];  // (shared: unload() frees it once)
          continue;
        }
        // The model as putModel lays it in the soup (its material, how it
        // sways), at the origin: the instance places it.
        Soup s;
        s.append(part(name), MatrixIdentity(), 1, k.sway, k.material);
        k.mesh[lod] = s.upload();
        if (const PatchModel* pm = lod == 0 ? patchModel(k.part) : nullptr) {
          // (Its colour and material are the whole model's.)
          std::vector<Color> col(pm->pos.size(), s.col[0]);
          std::vector<uint8_t> mat(pm->pos.size(), s.mat.empty() ? uint8_t(0) : s.mat[0]);
          Mesh v{};
          v.vertexCount = int(pm->pos.size());
          v.vertices = const_cast<float*>(&pm->pos[0].x), v.normals = const_cast<float*>(&pm->nrm[0].x);
          v.texcoords = const_cast<float*>(&pm->uv[0].x), v.colors = &col[0].r, v.materials = mat.data();
          k.patches = UploadPatches(v, *pm);
        }
      }
    });
    // (A job of its own: it is the biggest of them.)
    if (standing && k.sway && !k.bole && !full.mat.empty() && std::any_of(full.mat.begin(), full.mat.end(), hasLeafClumps))
      q.add(long(full.pos.size()) * 4, [&k] {
        Soup s;
        s.append(leafSprays(part(k.part)), MatrixIdentity(), 1, k.sway, k.material);
        k.spray = s.upload();
      });
  }
  for (DetailBlock& b : blocks)
    q.add(b.count, [&b] {
      b.mesh = b.inst.uploadInstances();
      b.inst = Soup{};  // (the GPU's copy is the one kept)
    });
}

void Detail::unload() {
  for (DetailKind& k : kinds) {
    for (int lod = 0; lod < 3; lod++) {
      bool shared = false;
      for (int j = 0; j < lod; j++) shared = shared || k.mesh[j].gpu == k.mesh[lod].gpu;
      if (!shared) UnloadMesh(k.mesh[lod]);
    }
    for (Mesh& m : k.mesh) m = Mesh{};
    UnloadMesh(k.patches), k.patches = Mesh{};
    UnloadMesh(k.spray), k.spray = Mesh{};
  }
  for (DetailBlock& b : blocks) UnloadMesh(b.mesh), b.mesh = Mesh{};
}

void drawDetail(Detail& d, SceneSink& out, Pass pass, Vector3 eye, const Matrix& viewProj, float maxReach, bool gated,
                const std::function<bool(int, int)>& show, float lastEdge, float band, bool fadeLevels) {
  if (gated && !gDetailOn) return;
  // A tree (or a shrub or a prop: Detail::standing) casts its shadow from its lighter
  // levels sooner: the shadow of a 4,000-triangle tree's twigs and the
  // _mid's bigger cards fall alike on the ground, and the trees' shadows
  // were most of their cost on the Xbox (1.6 of 3.4 ms).
  const float shadowK = pass == Pass::Shadow ? gTreeShadowLevels : 1.0f;
  // A kind's levels as distances from the eye: [from, to) each, the ones
  // that share a model run together. With band, each is drawn out to the
  // far side of the band round its own edges.
  struct Level {
    const Mesh* m;
    float from, to;
    bool patches = false;
  };
  const bool patches = (gGeoCull & kCullPatches) && out.takesPatches();
  auto levelsOf = [&](const DetailKind& k, Level* lv) {
    float n = k.levelNear > 0 ? k.levelNear * gDetailNear / kDetailNear : gDetailNear,
          l = k.levelLite > 0 ? k.levelLite * gDetailLite / kDetailLite : gDetailLite;
    const bool tree = d.standing;
    if (tree) n *= shadowK, l *= shadowK;
    // (No full model at all: it gave way to the mid twin 16 m from the
    // camera, so each tree's shadow, and the shade within its crown, changed
    // shape just as the rider came to it.)
    if (tree && pass == Pass::Shadow && gShadowSteady) n = 0;
    // (The leaves in clumps in the picture only: on the ground their shadow is the cards'.)
    const float sp = pass == Pass::Scene && gLeafSprays && k.spray.gpu ? std::min(gTreeSpray, n) : 0;
    const float e[5] = {0, sp, n, std::max(n, l), tree && lastEdge > 0 ? lastEdge : 1e9f};
    int c = 0;
    for (int lod = 0; lod < 4; lod++) {
      const float from = std::min(e[lod], e[4]), to = std::min(e[lod + 1], e[4]);
      if (to <= from) continue;
      const Mesh* m = lod == 0 ? &k.spray : &k.mesh[lod - 1];
      if (c > 0 && lv[c - 1].m->gpu == m->gpu) {
        lv[c - 1].to = to;
        continue;
      }
      lv[c++] = {m, from, to};
    }
    if (c > 0) lv[0].from = 0;
    // (All but the last, which is so light already.)
    if (patches && k.patches.gpu && c > 1) {
      lv[0] = {&k.patches, 0, lv[c - 2].to, true};
      lv[1] = lv[c - 1];
      c = 2;
    }
    return c;
  };
  const float bh = band * 0.5f;  // (half the band, as a share of its edge)
  for (DetailChunk& chunk : d.chunks) {
    const float dx = std::max({chunk.box.min.x - eye.x, 0.0f, eye.x - chunk.box.max.x}),
                dz = std::max({chunk.box.min.z - eye.z, 0.0f, eye.z - chunk.box.max.z});
    const float d2 = dx * dx + dz * dz;
    const float reach = std::min(chunk.reach * gDetailReach, maxReach);
    if (d2 > reach * reach) continue;
    // (As far as the wind and the bike move them: a tree's crown over a metre, what grows on the
    // ground, knee to head high, a quarter of that at most, meshes.cpp Soup::append.)
    if (!boxInView(chunk.box, viewProj, gOneWind && d.standing ? kSwayMost + 0.7f : 1.0f)) continue;
    if (show && !show(chunk.cx, chunk.cz)) continue;
    // Near the camera (out to the mid level's end), each small square its
    // own level (and out of reach or not); further off the whole square at once.
    constexpr float kPad = 1.5f;  // (a piece's own size past its origin)
    const float liteTo = std::max(gDetailLite, d.levelLite * gDetailLite / kDetailLite) * (1 + bh);
    const float nearSq = (liteTo + kDetailSub * 1.5f) * (liteTo + kDetailSub * 1.5f);
    // Each small square's nearest and farthest distance from the eye in x
    // and z: the reach is measured so, and the levels cross-fade by their
    // instances' origins measured so (world.hlsli lodCut, lodAt), so the
    // band round an edge always has both levels drawn for the origins in
    // it. (Measured to every pixel, up and down a tall tree's square, the
    // band took in a ring 20 m deep: both levels of every tree in it,
    // Xbox woods +0.5 ms.)
    float subLo[kDetailSubs * kDetailSubs], subHi[kDetailSubs * kDetailSubs];
    const bool split = d2 < nearSq;
    auto range = [&](float x0, float x1, float z0, float z1, float& lo, float& hi) {
      const float ex = std::max({x0 - eye.x, 0.0f, eye.x - x1}), ez = std::max({z0 - eye.z, 0.0f, eye.z - z1});
      const float fx = std::max(std::fabs(x0 - eye.x), std::fabs(x1 - eye.x)), fz = std::max(std::fabs(z0 - eye.z), std::fabs(z1 - eye.z));
      lo = std::sqrt(ex * ex + ez * ez);
      hi = std::sqrt(fx * fx + fz * fz);
    };
    if (split)
      for (int sz = 0; sz < kDetailSubs; sz++)
        for (int sx = 0; sx < kDetailSubs; sx++) {
          const float x0 = float(chunk.cx) * kDetailChunk + float(sx) * kDetailSub - kPad, x1 = x0 + kDetailSub + 2 * kPad;
          const float z0 = float(chunk.cz) * kDetailChunk + float(sz) * kDetailSub - kPad, z1 = z0 + kDetailSub + 2 * kPad;
          range(x0, x1, z0, z1, subLo[sz * kDetailSubs + sx], subHi[sz * kDetailSubs + sx]);
        }
    float chunkLo, chunkHi;
    range(chunk.box.min.x - kPad, chunk.box.max.x + kPad, chunk.box.min.z - kPad, chunk.box.max.z + kPad, chunkLo, chunkHi);
    chunkLo = std::sqrt(d2);  // (the whole square's level by its nearest point, as before)
    for (const DetailRange& r : chunk.ranges) {
      const DetailKind& k = d.kinds[size_t(r.kind)];
      if (pass == Pass::Shadow && !k.shadow) continue;
      if (!gDetailBoulders && k.levelNear > 0 && !d.standing) continue;  // (the boulders' kinds)
      if (!gBoles && k.bole) continue;
      const float rr = std::min(r.reach * gDetailReach, maxReach);
      if (d2 > rr * rr) continue;
      const Mesh& inst = d.blocks[size_t(r.block)].mesh;
      if (!inst.gpu) continue;
      Level lv[4];
      const int nl = levelsOf(k, lv);
      // Whether level i is drawn for a stretch lo..hi from the eye: hard
      // switches by its nearest point (as before); cross-fading, wherever
      // the stretch overlaps its levels' range and the bands round it.
      // (fadeLevels off: the levels switch at once among themselves, only
      // the last fading out round lastEdge.)
      auto drawn = [&](int i, float lo, float hi) {
        if (bh <= 0 || !fadeLevels) {
          for (int j = nl - 1; j >= 0; j--)
            if (lo >= lv[j].from) return j == i;
          return i == 0;
        }
        return lo < lv[i].to * (1 + bh) && hi > lv[i].from * (1 - bh);
      };
      // (Edges between its own levels negative: measured to the origin,
      // and the instances wholly past them folded away in the vertex
      // shader, detail.hlsli detailLodGone. The last level's edge into the
      // tiles' impostors (lastEdge) measured to the pixel, as theirs is.)
      auto fade = [&](int i) {
        const bool last = i == nl - 1 && lastEdge > 0 && lv[i].to < 1e8f;
        if (bh > 0 && fadeLevels)
          out.setLodFade(i > 0 ? -lv[i].from : 0, last ? lv[i].to : lv[i].to < 1e8f ? -lv[i].to : 0, band);
        else if (bh > 0)
          out.setLodFade(0, last ? lv[i].to : 0, band);
      };
      auto put = [&](int i, int from, int count) {
        if (lv[i].patches) out.drawPatches(*lv[i].m, inst, r.first + from, count, &r.at[size_t(from)]);
        else out.drawDetail(*lv[i].m, inst, r.first + from, count);
      };
      for (int i = 0; i < nl; i++) {
        if (!lv[i].m->gpu) continue;
        if (!split) {
          if (!drawn(i, chunkLo, chunkHi)) continue;
          fade(i);
          put(i, 0, r.count);
          continue;
        }
        // Runs of small squares that draw this level go as one draw.
        int runFrom = 0, runTo = 0;
        bool faded = false;
        auto flush = [&] {
          if (runTo > runFrom) {
            if (!faded) fade(i), faded = true;
            put(i, runFrom, runTo - runFrom);
          }
          runFrom = runTo = 0;
        };
        for (int s = 0; s < kDetailSubs * kDetailSubs; s++) {
          const int a = r.sub[s], b = r.sub[s + 1];
          if (b <= a) continue;
          bool on = subLo[s] <= rr && drawn(i, subLo[s], subHi[s]);
          // (The leaves in clumps are many triangles: only the small squares with a crown in view,
          // as far as the wind carries it.)
          if (on && lv[i].m == &k.spray) {
            const float moves = gOneWind ? kSwayMost + (gLeafFlutter ? kFlutterMost : 0) : 0.5f;
            const float x0 = float(chunk.cx) * kDetailChunk + float(s % kDetailSubs) * kDetailSub, z0 = float(chunk.cz) * kDetailChunk + float(s / kDetailSubs) * kDetailSub;
            on = boxInView({{x0 - r.wide, r.low, z0 - r.wide}, {x0 + kDetailSub + r.wide, r.high, z0 + kDetailSub + r.wide}}, viewProj, moves);
          }
          if (on && runTo > runFrom && a == runTo) {
            runTo = b;
            continue;
          }
          flush();
          if (on) runFrom = a, runTo = b;
        }
        flush();
      }
      if (bh > 0) out.setLodFade(0, 0, 0);
    }
  }
}

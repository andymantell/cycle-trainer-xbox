#include "detail.h"

#include <algorithm>
#include <cmath>
#include <map>

bool gDetailOn = true;
bool gTreesNew = true;
bool gDetailBoulders = true;
bool gRockMoss = true;
float gDetailReach = 1;
float gDetailNear = kDetailNear, gDetailLite = kDetailLite;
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
  // The squares in groups of kDetailGroup x kDetailGroup, group by group;
  // within a group, each model's ranges one after another, square by
  // square, so that far off (a square at one level throughout), drawDetail
  // draws a model's instances in a whole group of squares in one go.
  auto group = [](int c) { return int(std::floor(float(c) / float(kDetailGroup))); };
  std::vector<std::pair<int, int>> order;
  for (const auto& [key, list] : by)
    if (order.empty() || order.back() != std::make_pair(key.cx, key.cz)) order.push_back({key.cx, key.cz});
  std::sort(order.begin(), order.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
    const int ga = group(a.first), gb = group(b.first), ha = group(a.second), hb = group(b.second);
    return ga != gb ? ga < gb : ha != hb ? ha < hb : a < b;
  });
  std::map<std::pair<int, int>, size_t> chunkOf;
  for (const auto& ck : order) {
    chunkOf.emplace(ck, chunks.size());
    chunks.emplace_back();
    chunks.back().cx = ck.first, chunks.back().cz = ck.second;
  }
  for (const auto& [key, list] : by) {
    DetailChunk& chunk = chunks[chunkOf[{key.cx, key.cz}]];
    if (chunk.ranges.empty()) {
      const Vector3 a = pieces[size_t(list[0])].at;
      chunk.box = {a, a};
    }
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
    for (int i : list) {
      const DetailPiece& p = pieces[size_t(i)];
      r.reach = std::max(r.reach, p.reach);
      // (Room round each for its size: a branch is a metre or two long.)
      const float pad = 1.5f * p.scale + 0.5f;
      // (A tree: its own crown's reach and height, from the model.)
      const float wide = p.whole ? std::max(pad, partReach(kinds[size_t(p.kind)].part) * p.scale + 0.5f) : pad;
      const float high = p.whole ? std::max(pad, partSize(kinds[size_t(p.kind)].part) * p.scale + 0.5f) : pad;
      chunk.box.min = Vector3Min(chunk.box.min, {p.at.x - wide, p.at.y - pad, p.at.z - wide});
      chunk.box.max = Vector3Max(chunk.box.max, {p.at.x + wide, p.at.y + high, p.at.z + wide});
    }
    chunk.reach = std::max(chunk.reach, r.reach);
    chunk.ranges.push_back(r);
  }
  // Into blocks a group at a time (a group that won't fit in what's left
  // starts a new block), by model, then square.
  struct Slot {
    int kind;
    size_t chunk, range;
  };
  for (size_t g0 = 0; g0 < chunks.size();) {
    size_t g1 = g0;
    while (g1 < chunks.size() && group(chunks[g1].cx) == group(chunks[g0].cx) && group(chunks[g1].cz) == group(chunks[g0].cz)) g1++;
    std::vector<Slot> slots;
    int n = 0;
    for (size_t c = g0; c < g1; c++)
      for (size_t i = 0; i < chunks[c].ranges.size(); i++) slots.push_back({chunks[c].ranges[i].kind, c, i}), n += chunks[c].ranges[i].count;
    std::stable_sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) { return a.kind < b.kind; });
    if (blocks.empty() || blocks.back().count + n > kDetailBlock) blocks.emplace_back();
    for (const Slot& sl : slots) {
      DetailRange& r = chunks[sl.chunk].ranges[sl.range];
      if (blocks.back().count + r.count > kDetailBlock) blocks.emplace_back();  // (a group too big for one block)
      DetailBlock& b = blocks.back();
      r.block = int(blocks.size()) - 1;
      r.first = b.count;
      b.count += r.count;
      const DetailChunk& ck = chunks[sl.chunk];
      for (int i : by[{ck.cx, ck.cz, r.kind}]) packDetail(pieces[size_t(i)], b.inst);
    }
    g0 = g1;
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
      }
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
  }
  for (DetailBlock& b : blocks) UnloadMesh(b.mesh), b.mesh = Mesh{};
}

void drawDetail(Detail& d, SceneSink& out, Pass pass, Vector3 eye, const Matrix& viewProj, float maxReach, bool gated,
                const std::function<bool(int, int)>& show) {
  if (gated && !gDetailOn) return;
  // The far squares' draws, a model's runs gathered while they follow on.
  struct Pending {
    const Mesh* model = nullptr;
    const Mesh* inst = nullptr;
    int block = -1, from = 0, to = 0;
  };
  std::vector<Pending> pending(d.kinds.size());
  auto flushPending = [&out](Pending& pd) {
    if (pd.model && pd.to > pd.from) out.drawDetail(*pd.model, *pd.inst, pd.from, pd.to - pd.from);
    pd = Pending{};
  };
  // The furthest any kind's mid level reaches: within it (and a little
  // more), each small square picks its own level.
  for (DetailChunk& chunk : d.chunks) {
    const float dx = std::max({chunk.box.min.x - eye.x, 0.0f, eye.x - chunk.box.max.x}),
                dz = std::max({chunk.box.min.z - eye.z, 0.0f, eye.z - chunk.box.max.z});
    const float d2 = dx * dx + dz * dz;
    const float reach = std::min(chunk.reach * gDetailReach, maxReach);
    if (d2 > reach * reach) continue;
    if (!boxInView(chunk.box, viewProj, 1.0f)) continue;
    if (show && !show(chunk.cx, chunk.cz)) continue;
    // A kind with levels of its own: those, scaled as the global ones are.
    // A tree (levels from kTreeNear) casts its shadow from its lighter
    // levels sooner: the shadow of a 4,000-triangle tree's twigs and the
    // _mid's bigger cards fall alike on the ground, and the trees' shadows
    // were most of their cost on the Xbox (1.6 of 3.4 ms).
    const float shadowK = pass == Pass::Shadow ? gTreeShadowLevels : 1.0f;
    auto lodAt = [shadowK](const DetailKind& k, float dd) {
      float n = k.levelNear > 0 ? k.levelNear * gDetailNear / kDetailNear : gDetailNear,
            l = k.levelLite > 0 ? k.levelLite * gDetailLite / kDetailLite : gDetailLite;
      if (k.levelNear >= kTreeNear) n *= shadowK, l *= shadowK;
      return dd > l * l ? 2 : dd > n * n ? 1 : 0;
    };
    // Near the camera (out to the mid level's end), each small square its
    // own level (and out of reach or not); further off the whole square at once.
    constexpr float kPad = 1.5f;  // (a piece's own size past its origin)
    const float liteTo = std::max(gDetailLite, d.levelLite * gDetailLite / kDetailLite);
    const float nearSq = (liteTo + kDetailSub * 1.5f) * (liteTo + kDetailSub * 1.5f);
    float subD2[kDetailSubs * kDetailSubs];
    const bool split = d2 < nearSq;
    if (split)
      for (int sz = 0; sz < kDetailSubs; sz++)
        for (int sx = 0; sx < kDetailSubs; sx++) {
          const float x0 = float(chunk.cx) * kDetailChunk + float(sx) * kDetailSub - kPad, x1 = x0 + kDetailSub + 2 * kPad;
          const float z0 = float(chunk.cz) * kDetailChunk + float(sz) * kDetailSub - kPad, z1 = z0 + kDetailSub + 2 * kPad;
          const float ex = std::max({x0 - eye.x, 0.0f, eye.x - x1}), ez = std::max({z0 - eye.z, 0.0f, eye.z - z1});
          subD2[sz * kDetailSubs + sx] = ex * ex + ez * ez;
        }
    for (const DetailRange& r : chunk.ranges) {
      const DetailKind& k = d.kinds[size_t(r.kind)];
      if (pass == Pass::Shadow && !k.shadow) continue;
      if (!gDetailBoulders && k.levelNear > 0 && k.levelNear < kTreeNear) continue;  // (the boulders' kinds)
      const float rr = std::min(r.reach * gDetailReach, maxReach);
      if (d2 > rr * rr) continue;
      const Mesh& inst = d.blocks[size_t(r.block)].mesh;
      if (!inst.gpu) continue;
      if (!split) {
        // (Its next square's run of the same model, straight after it in
        // the same block: one draw for both. Detail::finish lays them so.)
        const Mesh& model = k.mesh[lodAt(k, d2)];
        if (!model.gpu) continue;
        Pending& pd = pending[size_t(r.kind)];
        if (pd.model && pd.model->gpu == model.gpu && pd.block == r.block && pd.to == r.first) {
          pd.to += r.count;
          continue;
        }
        flushPending(pd);
        pd = {&model, &inst, r.block, r.first, r.first + r.count};
        continue;
      }
      // Runs of small squares that draw the same model go as one draw.
      const Mesh* runModel = nullptr;
      int runFrom = 0, runTo = 0;
      auto flush = [&] {
        if (runModel && runTo > runFrom) out.drawDetail(*runModel, inst, r.first + runFrom, runTo - runFrom);
        runModel = nullptr;
      };
      for (int s = 0; s < kDetailSubs * kDetailSubs; s++) {
        const int a = r.sub[s], b = r.sub[s + 1];
        if (b <= a) continue;
        const Mesh* m = subD2[s] > rr * rr ? nullptr : &k.mesh[lodAt(k, subD2[s])];
        if (m && !m->gpu) m = nullptr;
        if (m != nullptr && runModel != nullptr && m->gpu == runModel->gpu && a == runTo) {
          runTo = b;
          continue;
        }
        flush();
        if (m) runModel = m, runFrom = a, runTo = b;
      }
      flush();
    }
  }
  for (Pending& pd : pending) flushPending(pd);
}

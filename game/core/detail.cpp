#include "detail.h"

#include <algorithm>
#include <cmath>
#include <map>

bool gDetailOn = true;
float gDetailReach = 1;

int Detail::kind(const std::string& part, bool sway, bool shadow, uint8_t material) {
  for (size_t i = 0; i < kinds.size(); i++)
    if (kinds[i].part == part && kinds[i].sway == sway && kinds[i].shadow == shadow && kinds[i].material == material) return int(i);
  DetailKind k;
  k.part = part, k.sway = sway, k.shadow = shadow, k.material = material;
  kinds.push_back(k);
  return int(kinds.size()) - 1;
}

// Each instance (the GPU's second vertex stream; detail_vs.hlsl):
//   pos  where its origin stands (on the land)
//   nrm  x: its turn (radians), y: its size, z: its lean (radians)
//   col  r: its brightness / 2; g: its rank, 0..1 (the order in which they
//        thin out with distance); b: its reach / 128 m; a: unused (1)
//   uv   the lean's axis, x and z (level: its y is 0)
void packDetail(const DetailPiece& p, Soup& into) {
  auto u8 = [](float v) { return (unsigned char)std::clamp(std::lround(v * 255), 0L, 255L); };
  into.pos.push_back(p.at);
  into.nrm.push_back({p.yaw, p.scale, p.tilt});
  into.col.push_back({u8(p.tint / 2), u8(p.rank), u8(p.reach / 128), 255});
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
  std::map<std::pair<int, int>, size_t> chunkOf;
  for (const auto& [key, list] : by) {
    auto ck = std::make_pair(key.cx, key.cz);
    auto it = chunkOf.find(ck);
    if (it == chunkOf.end()) {
      it = chunkOf.emplace(ck, chunks.size()).first;
      chunks.emplace_back();
      const Vector3 a = pieces[size_t(list[0])].at;
      chunks.back().box = {a, a};
    }
    DetailChunk& chunk = chunks[it->second];
    DetailRange r;
    r.kind = key.kind;
    r.count = int(list.size());
    for (int i : list) {
      const DetailPiece& p = pieces[size_t(i)];
      r.reach = std::max(r.reach, p.reach);
      // (Room round each for its size: a branch is a metre or two long.)
      const float pad = 1.5f * p.scale + 0.5f;
      chunk.box.min = Vector3Min(chunk.box.min, {p.at.x - pad, p.at.y - pad, p.at.z - pad});
      chunk.box.max = Vector3Max(chunk.box.max, {p.at.x + pad, p.at.y + pad, p.at.z + pad});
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
      for (int lod = 0; lod < 2; lod++) {
        const std::string name = lod == 1 && hasPart(k.part + "_far") ? k.part + "_far" : k.part;
        if (lod == 1 && name == k.part) {
          k.mesh[1] = k.mesh[0];
          break;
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
      b.mesh = b.inst.upload();
      b.inst = Soup{};  // (the GPU's copy is the one kept)
    });
}

void Detail::unload() {
  for (DetailKind& k : kinds) {
    const bool same = k.mesh[1].gpu == k.mesh[0].gpu;
    UnloadMesh(k.mesh[0]);
    if (!same) UnloadMesh(k.mesh[1]);
    k.mesh[0] = k.mesh[1] = Mesh{};
  }
  for (DetailBlock& b : blocks) UnloadMesh(b.mesh), b.mesh = Mesh{};
}

void drawDetail(Detail& d, SceneSink& out, Pass pass, Vector3 eye, const Matrix& viewProj) {
  if (!gDetailOn) return;
  for (DetailChunk& chunk : d.chunks) {
    const float dx = std::max({chunk.box.min.x - eye.x, 0.0f, eye.x - chunk.box.max.x}),
                dz = std::max({chunk.box.min.z - eye.z, 0.0f, eye.z - chunk.box.max.z});
    const float d2 = dx * dx + dz * dz;
    const float reach = chunk.reach * gDetailReach;
    if (d2 > reach * reach) continue;
    if (!boxInView(chunk.box, viewProj, 1.0f)) continue;
    const bool lite = d2 > kDetailLite * kDetailLite;
    for (const DetailRange& r : chunk.ranges) {
      const DetailKind& k = d.kinds[size_t(r.kind)];
      if (pass == Pass::Shadow && !k.shadow) continue;
      const float rr = r.reach * gDetailReach;
      if (d2 > rr * rr) continue;
      const Mesh& inst = d.blocks[size_t(r.block)].mesh;
      const Mesh& model = k.mesh[lite ? 1 : 0];
      if (!inst.gpu || !model.gpu) continue;
      out.drawDetail(model, inst, r.first, r.count);
    }
  }
}

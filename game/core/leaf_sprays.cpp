#include "leaf_sprays.h"

#include <algorithm>
#include <cmath>

#include "leaf_patches.h"
#include "material.h"

bool gLeafSprays = true, gLeafEdgeFade = true, gLeafFlutter = true;

namespace {
constexpr float kAtlas = 1024;  // (leaf_patches.h is in its pixels)

const LeafTree* treeOf(uint8_t material) {
  if (!isPlantMaterial(material)) return nullptr;
  const int layer = material - kPlantMaterial;
  if (layer >= kPlantLayers) return nullptr;
  for (const LeafTree& t : kLeafTrees)
    if (std::strcmp(t.atlas, kPlantAtlases[layer]) == 0) return &t;
  return nullptr;
}

// 0..1, the same for the same card, clump and purpose every time.
float roll01(uint32_t card, uint32_t clump, uint32_t what) {
  uint32_t h = card * 374761393u + clump * 668265263u + what * 2246822519u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h = (h ^ (h >> 16)) * 2654435761u;
  h ^= h >> 15;
  return float(h & 0xffffff) / float(0x1000000);
}

Vector3 turned(Vector3 v, Vector3 axis, float a) {  // (Rodrigues)
  const float c = std::cos(a), s = std::sin(a);
  return Vector3Add(Vector3Add(Vector3Scale(v, c), Vector3Scale(Vector3CrossProduct(axis, v), s)), Vector3Scale(axis, Vector3DotProduct(axis, v) * (1 - c)));
}

// A quantity that is linear over a triangle, by the atlas's pixels.
struct Across {
  Vector3 at0, du, dv;
  Vector2 t0;
  Across(const Vector3* v, const Vector2* t) : at0(v[0]), t0(t[0]) {
    const float u1 = t[1].x - t[0].x, v1 = t[1].y - t[0].y, u2 = t[2].x - t[0].x, v2 = t[2].y - t[0].y;
    const float k = 1 / (u1 * v2 - u2 * v1);
    const Vector3 a = Vector3Subtract(v[1], v[0]), b = Vector3Subtract(v[2], v[0]);
    du = Vector3Scale(Vector3Subtract(Vector3Scale(a, v2), Vector3Scale(b, v1)), k);
    dv = Vector3Scale(Vector3Subtract(Vector3Scale(b, u1), Vector3Scale(a, u2)), k);
  }
  Vector3 operator()(Vector2 t) const { return Vector3Add(at0, Vector3Add(Vector3Scale(du, t.x - t0.x), Vector3Scale(dv, t.y - t0.y))); }
};

// One clump of a card: out of the card's plane about the point it hangs
// from, and folded along its middle.
void clump(Soup& out, const LeafTree& tree, const LeafPatch& p, uint32_t card, uint32_t n, const Across& pos, const Across& nrm, Color col, uint8_t material) {
  auto px = [](const int16_t* q) { return Vector2{float(q[0]), float(q[1])}; };
  const Vector3 hang = pos(px(p.hang));
  const Vector3 face = Vector3Normalize(Vector3CrossProduct(pos.du, pos.dv));
  Vector3 mid = Vector3Subtract(pos(px(p.centre)), hang);
  mid = Vector3LengthSqr(mid) > 1e-8f ? Vector3Normalize(mid) : Vector3Normalize(Vector3Negate(pos.dv));
  const Vector3 side = Vector3CrossProduct(face, mid);
  const Vector3 lit = Vector3Normalize(nrm(px(p.centre)));
  // (Never quite in the plane: a clump that stayed in it would still smear with the card.)
  const float r = roll01(card, n, 1) * 2 - 1;
  const float pitch = (r < 0 ? -1.0f : 1.0f) * (0.25f + 0.75f * std::fabs(r)) * tree.pitch;
  const float roll = (roll01(card, n, 2) * 2 - 1) * tree.roll;
  const float fold = tree.fold * (0.3f + 0.7f * roll01(card, n, 3));
  // Two triangles, folded where they meet: across the diagonal that lies
  // nearer the clump's middle line. (An outline of three corners is flat.)
  Vector3 at[4];
  Vector2 t[4];
  const int count = std::min(int(p.corners), 4);
  for (int k = 0; k < count; k++) t[k] = px(p.at[k]), at[k] = Vector3Subtract(pos(t[k]), hang);
  int d = 0;  // the diagonal: d and d + 2
  if (count == 4) {
    const Vector3 a = Vector3Normalize(Vector3Subtract(at[2], at[0])), b = Vector3Normalize(Vector3Subtract(at[3], at[1]));
    d = std::fabs(Vector3DotProduct(a, mid)) >= std::fabs(Vector3DotProduct(b, mid)) ? 0 : 1;
    const Vector3 along = Vector3Normalize(Vector3Subtract(at[d + 2], at[d]));
    for (int k : {d + 1, (d + 3) % 4}) {  // (both to the same side of the clump's plane)
      const Vector3 out0 = Vector3Subtract(at[k], at[d]);
      const float off = Vector3DotProduct(out0, Vector3CrossProduct(face, along));
      at[k] = Vector3Add(at[d], turned(out0, along, off > 0 ? fold : -fold));
    }
  }
  auto tilt = [&](Vector3 v) { return turned(turned(v, mid, roll), side, pitch); };
  // Lit partly as the crown (the cards' normals are bent out from its
  // heart), partly by its own way of facing: a leaf here and there catches
  // the sun, as in a real crown.
  const Vector3 n1 = Vector3Normalize(Vector3Lerp(lit, tilt(lit), 0.6f));
  const Vector3 nn[3] = {n1, n1, n1};
  for (int k = 0; k < count; k++) at[k] = Vector3Add(hang, tilt(at[k])), t[k] = {t[k].x / kAtlas, t[k].y / kAtlas};
  for (int k = 0; k + 2 < count; k++) {
    const int a = d, b = (d + 1 + k) % count, c = (d + 2 + k) % count;
    const Vector3 pp[3] = {at[a], at[b], at[c]};
    const Vector2 tt[3] = {t[a], t[b], t[c]};
    out.tri(pp, nn, tt, col, material);
    // (How it flutters: how far each corner is from where the clump hangs,
    // in half centimetres, and the clump's own time. detail.hlsli leafFlutter.)
    out.blend.resize(out.pos.size(), 0);
    for (int q = 0; q < 3; q++) {
      const float far = std::min(Vector3Distance(pp[q], hang) * 200, 255.0f);
      out.blend[out.pos.size() - 3 + size_t(q)] = uint16_t(int(far) | int(roll01(card, n, 4) * 255) << 8);
    }
  }
}
}  // namespace

bool hasLeafSprays(uint8_t material) { return treeOf(material) != nullptr; }
bool hasLeafClumps(uint8_t material) {
  const LeafTree* t = treeOf(material);
  return t && t->count > 0;
}

Soup leafSprays(const Soup& s) {
  Soup out;
  if (s.uv.size() != s.pos.size() || s.nrm.size() != s.pos.size() || s.mat.size() != s.pos.size()) return s;
  uint32_t card = 0;
  for (size_t i = 0; i + 2 < s.pos.size(); i += 3) {
    const LeafTree* tree = treeOf(s.mat[i]);
    // A card: two triangles that share an edge and cover a cell's whole
    // width (a bent card is two such, each a part of its height).
    const LeafPatch* cell = nullptr;
    float v0 = 0, v1 = 0;
    if (tree && i + 5 < s.pos.size()) {
      float u0 = 1e9f, u1 = -1e9f;
      v0 = 1e9f, v1 = -1e9f;
      int shared = 0;
      for (size_t k = i; k < i + 6; k++) {
        u0 = std::min(u0, s.uv[k].x * kAtlas), u1 = std::max(u1, s.uv[k].x * kAtlas);
        v0 = std::min(v0, s.uv[k].y * kAtlas), v1 = std::max(v1, s.uv[k].y * kAtlas);
      }
      for (size_t a = i; a < i + 3; a++)
        for (size_t b = i + 3; b < i + 6; b++) shared += Vector3DistanceSqr(s.pos[a], s.pos[b]) < 1e-10f;
      if (shared == 2)
        for (int k = 0; k < tree->count && !cell; k++) {
          const LeafPatch& p = kLeafPatches[tree->first + k];
          if (std::fabs(u0 - p.cell[0]) < 3 && std::fabs(u1 - p.cell[2]) < 3 && v0 > p.cell[1] - 3 && v1 < p.cell[3] + 3) cell = &p;
        }
    }
    if (!cell) {
      out.tri(&s.pos[i], &s.nrm[i], &s.uv[i], s.col[i], s.mat[i]);
      continue;
    }
    Vector2 t[3];
    for (int k = 0; k < 3; k++) t[k] = {s.uv[i + size_t(k)].x * kAtlas, s.uv[i + size_t(k)].y * kAtlas};
    const Across pos(&s.pos[i], t), nrm(&s.nrm[i], t);
    card++;
    for (int k = 0; k < tree->count; k++) {
      const LeafPatch& p = kLeafPatches[tree->first + k];
      if (std::memcmp(p.cell, cell->cell, sizeof p.cell) != 0) continue;
      // (Of a bent card, the half its middle is in. The cells' edges: some way past.)
      const float c = p.centre[1];
      if ((c < v0 && v0 > p.cell[1] + 3) || (c >= v1 && v1 < p.cell[3] - 3)) continue;
      clump(out, *tree, p, card, uint32_t(k), pos, nrm, s.col[i], s.mat[i]);
    }
    i += 3;
  }
  if (!out.blend.empty()) out.blend.resize(out.pos.size(), 0);
  return out;
}

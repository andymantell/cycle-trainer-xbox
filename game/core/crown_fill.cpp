#include "crown_fill.h"

#include <cstring>

#include "crown_fill_table.h"
#include "material.h"

bool gCrownFill = true;

float crownFill(const std::string& model, int level) {
  if (level < 1 || level > 2) return 1;
  for (const CrownFill& c : kCrownFill)
    if (model == c.model) return level == 1 ? c.mid : c.far_;
  return 1;
}

Soup fillCrown(const Soup& tree, float k) {
  Soup out = tree;
  const size_t n = tree.pos.size();
  if (tree.uv.size() != n || tree.mat.size() != n) return out;
  // (The bark has the atlases' left edge, up to 96 of their 1024 pixels.)
  auto leaf = [&](size_t i) { return isPlantMaterial(tree.mat[i]) && tree.uv[i].x > 0.0942f && tree.uv[i + 1].x > 0.0942f && tree.uv[i + 2].x > 0.0942f; };
  auto joined = [&](size_t a, size_t b) {  // two triangles with an edge in common
    int shared = 0;
    for (size_t i = a; i < a + 3; i++)
      for (size_t j = b; j < b + 3; j++) shared += Vector3DistanceSqr(tree.pos[i], tree.pos[j]) < 1e-10f;
    return shared >= 2;
  };
  for (size_t from = 0; from + 2 < n;) {
    if (!leaf(from)) {
      from += 3;
      continue;
    }
    size_t to = from + 3;  // a card: the triangles in a row that hang together
    while (to + 2 < n && leaf(to) && joined(to - 3, to)) to += 3;
    Vector3 lo = tree.pos[from], hi = lo;
    for (size_t i = from; i < to; i++) lo = Vector3Min(lo, tree.pos[i]), hi = Vector3Max(hi, tree.pos[i]);
    const Vector3 mid = Vector3Scale(Vector3Add(lo, hi), 0.5f);
    for (size_t i = from; i < to; i++) out.pos[i] = Vector3Add(mid, Vector3Scale(Vector3Subtract(tree.pos[i], mid), k));
    from = to;
  }
  return out;
}

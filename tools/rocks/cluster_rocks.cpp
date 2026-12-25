// cluster_rocks.cpp - a scanned rock cut into small patches at every level of
// detail, for the game to choose among patch by patch (game/core/patches.h).
// Built and run by build_rock_patches.py, which says where meshoptimizer
// comes from and what the files hold:
//
//     cluster_rocks <in: vertices, triangles> <out.patches> <height of the rock, m> [<out.levels> <triangles>...]
//
// With levels, the input is a scan that keeps its own photo (tools/plants/build_deadwood.py):
// after the vertices come their normals and texture coordinates, which the patches then
// keep ("PAT2"), and the whole of it is cut down to each number of triangles as well.
//
// clusterlod.h (meshoptimizer's) does the cutting, after Unreal's Nanite:
// patches of up to 64 triangles; neighbouring patches in groups; each group
// simplified to half its triangles with its rim held still, and cut into
// patches again; and so on, till one patch is left. The rims being shared,
// any mix of patches fits together without a crack as long as a group's go
// together, which they do because all of a group's hold the same ball and
// error.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "meshoptimizer.h"
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"

namespace {
constexpr int kTris = 64;            // game/core/geo_cull.h kClusterTris
constexpr int kRays = 48;            // as build_boulders.py scan_occlusion
constexpr float kReach = 0.6f;       // metres
constexpr float kPhotoWeight = 0.5f;    // and a slid photo
constexpr float kNormalWeight = 0.15f;  // how much a turned normal counts as an error, against a moved surface

struct V {
  float x, y, z;
};
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V unit(V a) {
  const float l = std::sqrt(dot(a, a));
  return l > 1e-20f ? a * (1 / l) : V{0, 1, 0};
}
float& axisOf(V& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

// The triangles in a tree of boxes, for the rays.
struct Tree {
  struct Node {
    V lo, hi;
    int first, count, right;  // count 0: two children, the next node and `right`
  };
  std::vector<Node> nodes;
  std::vector<int> order;
  std::vector<V> a, e1, e2;

  Tree(const std::vector<V>& p, const std::vector<unsigned>& ix) {
    const int n = int(ix.size() / 3);
    std::vector<V> mid(n);
    for (int t = 0; t < n; t++) {
      const V q = p[ix[t * 3]], r = p[ix[t * 3 + 1]], s = p[ix[t * 3 + 2]];
      a.push_back(q), e1.push_back(r - q), e2.push_back(s - q);
      mid[t] = (q + r + s) * (1 / 3.0f);
      order.push_back(t);
    }
    split(0, n, mid);
  }
  int split(int from, int to, std::vector<V>& mid) {
    const int at = int(nodes.size());
    nodes.push_back({{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}, from, to - from, 0});
    V lo = nodes[at].lo, hi = nodes[at].hi;
    for (int i = from; i < to; i++) {
      const int t = order[i];
      for (V q : {a[t], a[t] + e1[t], a[t] + e2[t]})
        for (int k = 0; k < 3; k++) axisOf(lo, k) = std::min(axisOf(lo, k), axisOf(q, k)), axisOf(hi, k) = std::max(axisOf(hi, k), axisOf(q, k));
    }
    nodes[at].lo = lo, nodes[at].hi = hi;
    if (to - from <= 4) return at;
    const V d = hi - lo;
    const int k = d.x > d.y && d.x > d.z ? 0 : d.y > d.z ? 1 : 2;
    const int half = (from + to) / 2;
    std::nth_element(order.begin() + from, order.begin() + half, order.begin() + to, [&](int i, int j) { return axisOf(mid[i], k) < axisOf(mid[j], k); });
    split(from, half, mid);
    const int right = split(half, to, mid);
    nodes[at].count = 0, nodes[at].right = right;
    return at;
  }
  // How far along d the first triangle is, or `most`.
  float hit(V o, V d, float most) const {
    const V inv{1 / d.x, 1 / d.y, 1 / d.z};
    int stack[64], top = 0;
    stack[top++] = 0;
    while (top) {
      const Node& n = nodes[size_t(stack[--top])];
      const float x0 = (n.lo.x - o.x) * inv.x, x1 = (n.hi.x - o.x) * inv.x, y0 = (n.lo.y - o.y) * inv.y, y1 = (n.hi.y - o.y) * inv.y,
                  z0 = (n.lo.z - o.z) * inv.z, z1 = (n.hi.z - o.z) * inv.z;
      const float in = std::max({std::min(x0, x1), std::min(y0, y1), std::min(z0, z1), 0.0f});
      if (in > std::min({std::max(x0, x1), std::max(y0, y1), std::max(z0, z1), most})) continue;
      if (n.count == 0) {
        stack[top++] = n.right, stack[top++] = int(&n - nodes.data()) + 1;
        continue;
      }
      for (int i = n.first; i < n.first + n.count; i++) {
        const int t = order[size_t(i)];
        const V h = cross(d, e2[t]);
        const float det = dot(e1[t], h);
        if (std::fabs(det) < 1e-14f) continue;
        const V s = o - a[t];
        const float u = dot(s, h) / det;
        if (u < 0 || u > 1) continue;
        const V q = cross(s, e1[t]);
        const float v = dot(d, q) / det, l = dot(e2[t], q) / det;
        if (v >= 0 && u + v <= 1 && l > 0) most = std::min(most, l);
      }
    }
    return most;
  }
};

// As game/core/patches.h Patch.
struct Patch {
  float self[4], coarser[4], ball[4], cone[4];
  float selfError, coarserError;
  uint32_t tris, pad;
};
static_assert(sizeof(Patch) == 80, "as the game reads it");
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  const bool photo = argc > 5;
  std::FILE* f = std::fopen(argv[1], "rb");
  int n[2];
  if (!f || std::fread(n, 4, 2, f) != 2) return 1;
  std::vector<V> p(static_cast<size_t>(n[0]));
  std::vector<unsigned> ix(static_cast<size_t>(n[1]) * 3);
  std::vector<V> own(photo ? p.size() : 0);
  std::vector<float> uv(photo ? p.size() * 2 : 0);
  if (std::fread(p.data(), 12, p.size(), f) != p.size() || std::fread(own.data(), 12, own.size(), f) != own.size() ||
      std::fread(uv.data(), 4, uv.size(), f) != uv.size() || std::fread(ix.data(), 4, ix.size(), f) != ix.size())
    return 1;
  std::fclose(f);
  const float height = std::strtof(argv[3], nullptr);

  // Normals, by area.
  std::vector<V> nrm(p.size(), V{0, 0, 0});
  for (size_t t = 0; t < ix.size(); t += 3) {
    const V q = cross(p[ix[t + 1]] - p[ix[t]], p[ix[t + 2]] - p[ix[t]]);
    for (int k = 0; k < 3; k++) nrm[ix[t + k]] = nrm[ix[t + k]] + q;
  }
  for (V& q : nrm) q = unit(q);
  if (photo) nrm = own;  // (split at the photo's seams, but turned the same way)

  // How open to the sky each vertex is: build_boulders.py scan_occlusion.
  std::vector<float> ao(p.size());
  {
    const Tree tree(p, ix);
    for (size_t i = 0; i < p.size(); i++) {
      const V m = nrm[i], o = p[i] + m * 0.004f;
      const V t1 = unit(cross(m, std::fabs(m.y) < 0.9f ? V{0, 1, 0} : V{1, 0, 0})), t2 = cross(m, t1);
      const float spin = float((i * 2654435761u) & 0xffff) / 65536.0f;
      float shut = 0;
      for (int k = 0; k < kRays; k++) {
        const float u = (float(k) + 0.5f) / float(kRays), r = std::sqrt(1 - u * u), a = 6.2831853f * (float(k) * 0.6180340f + spin);
        const V d = t1 * (r * std::cos(a)) + t2 * (r * std::sin(a)) + m * u;
        const float l = tree.hit(o, d, kReach);
        if (l < kReach) shut += std::sqrt(1 - l / kReach);
      }
      ao[i] = 1 - shut / float(kRays);
    }
    // Evened with the neighbours', twice (so few rays are grainy), and scaled so that the open faces come out at 1.
    for (int round = 0; round < 2; round++) {
      std::vector<float> sum = ao;
      std::vector<int> c(p.size(), 1);
      for (size_t t = 0; t < ix.size(); t += 3)
        for (int k = 0; k < 3; k++) sum[ix[t + k]] += ao[ix[t + (k + 1) % 3]] + ao[ix[t + (k + 2) % 3]], c[ix[t + k]] += 2;
      for (size_t i = 0; i < p.size(); i++) ao[i] = sum[i] / float(c[i]);
    }
    std::vector<float> above;
    for (size_t i = 0; i < p.size(); i++)
      if (p[i].y > 0) above.push_back(ao[i]);
    std::nth_element(above.begin(), above.begin() + long(above.size() * 9 / 10), above.end());
    const float open = above[above.size() * 9 / 10];
    for (float& q : ao) q = std::clamp(q / open, 0.0f, 1.0f);
  }

  clodConfig config = clodDefaultConfig(kTris);
  config.max_vertices = kTris;
  clodMesh mesh{};
  std::vector<float> attr;  // the normal, and with a photo where on it
  for (size_t i = 0; i < p.size(); i++) {
    attr.insert(attr.end(), {nrm[i].x, nrm[i].y, nrm[i].z});
    if (photo) attr.insert(attr.end(), {uv[i * 2], uv[i * 2 + 1]});
  }
  const size_t attrs = photo ? 5 : 3;
  const float weights[5] = {kNormalWeight, kNormalWeight, kNormalWeight, kPhotoWeight, kPhotoWeight};
  mesh.indices = ix.data(), mesh.index_count = ix.size(), mesh.vertex_count = p.size();
  mesh.vertex_positions = &p[0].x, mesh.vertex_positions_stride = sizeof(V);
  mesh.vertex_attributes = attr.data(), mesh.vertex_attributes_stride = attrs * sizeof(float);
  mesh.attribute_weights = weights, mesh.attribute_count = attrs;
  struct Made {
    Patch p;
    std::vector<unsigned> ix;
  };
  std::vector<Made> made;
  std::vector<clodBounds> groups;
  int levels = 0;
  clodBuild(config, mesh, [&](clodGroup g, const clodCluster* c, size_t count) {
    levels = std::max(levels, g.depth + 1);
    for (size_t i = 0; i < count; i++) {
      Made m{};
      auto put = [](float* to, float& error, const clodBounds& b) {
        std::memcpy(to, b.center, 12), to[3] = b.radius, error = std::min(b.error, 1e9f);  // (the last patch's: never small enough to be left for a coarser)
      };
      const bool scan = c[i].refined < 0;
      put(m.p.self, m.p.selfError, scan ? c[i].bounds : groups[size_t(c[i].refined)]);
      if (scan) m.p.selfError = 0;
      put(m.p.coarser, m.p.coarserError, g.simplified);
      const meshopt_Bounds b = meshopt_computeClusterBounds(c[i].indices, c[i].index_count, &p[0].x, p.size(), sizeof(V));
      std::memcpy(m.p.ball, b.center, 12), m.p.ball[3] = b.radius;
      std::memcpy(m.p.cone, b.cone_axis, 12), m.p.cone[3] = b.cone_cutoff;
      m.p.tris = uint32_t(c[i].index_count / 3);
      m.ix.assign(c[i].indices, c[i].indices + c[i].index_count);
      made.push_back(std::move(m));
    }
    groups.push_back(g.simplified);
    return int(groups.size()) - 1;
  });
  // The coarsest first: what a rock so far off can want is then the first so many.
  std::stable_sort(made.begin(), made.end(), [](const Made& a, const Made& b) { return a.p.coarserError > b.p.coarserError; });

  // The vertices in the order they are first wanted.
  std::vector<int> at(p.size(), -1);
  std::vector<unsigned> order;
  std::vector<uint16_t> out;
  for (const Made& m : made) {
    for (size_t i = 0; i < size_t(kTris) * 3; i++) {
      const unsigned v = m.ix[std::min(i, m.ix.size() - 1)];  // (filled up with triangles of no size)
      if (at[v] < 0) at[v] = int(order.size()), order.push_back(v);
      out.push_back(uint16_t(at[v]));
    }
  }
  if (order.size() > 0xffff) return std::fprintf(stderr, "too many vertices for 16-bit indices\n"), 1;

  V lo = p[0], hi = p[0];
  for (V q : p)
    for (int k = 0; k < 3; k++) axisOf(lo, k) = std::min(axisOf(lo, k), axisOf(q, k)), axisOf(hi, k) = std::max(axisOf(hi, k), axisOf(q, k));
  const V size = hi - lo;
  f = std::fopen(argv[2], "wb");
  if (!f) return 1;
  const uint32_t head[4] = {photo ? 0x32544150u /* PAT2 */ : 0x31544150u /* PAT1 */, uint32_t(order.size()), uint32_t(made.size()), 0};
  std::fwrite(head, 4, 4, f);
  std::fwrite(&lo, 4, 3, f), std::fwrite(&size, 4, 3, f), std::fwrite(&height, 4, 1, f);
  for (unsigned v : order) {
    const V q = p[v] - lo, m = nrm[v];
    auto u16 = [](float x) { return uint16_t(std::lround(std::clamp(x, 0.0f, 1.0f) * 65535)); };
    auto s16 = [](float x) { return uint16_t(int16_t(std::lround(std::clamp(x, -1.0f, 1.0f) * 32767))); };
    // The normal folded onto a square (an octahedron).
    const float l = std::fabs(m.x) + std::fabs(m.y) + std::fabs(m.z);
    float a = m.x / l, b = m.y / l;
    if (m.z < 0) {
      const float a0 = a;
      a = (1 - std::fabs(b)) * (a0 >= 0 ? 1.0f : -1.0f), b = (1 - std::fabs(a0)) * (b >= 0 ? 1.0f : -1.0f);
    }
    const uint16_t w[6] = {u16(q.x / size.x), u16(q.y / size.y), u16(q.z / size.z), s16(a), s16(b), u16(ao[v])};
    std::fwrite(w, 2, 6, f);
    if (photo) {
      const uint16_t at2[2] = {u16(uv[v * 2]), u16(uv[v * 2 + 1])};
      std::fwrite(at2, 2, 2, f);
    }
  }
  for (const Made& m : made) std::fwrite(&m.p, sizeof m.p, 1, f);
  std::fwrite(out.data(), 2, out.size(), f);
  std::fclose(f);
  if (photo && (f = std::fopen(argv[4], "wb"))) {
    for (int a = 5; a < argc; a++) {
      const size_t want = size_t(std::atoi(argv[a])) * 3;
      std::vector<unsigned> lod(ix.size());
      size_t got = meshopt_simplifyWithAttributes(lod.data(), ix.data(), ix.size(), &p[0].x, p.size(), sizeof(V), attr.data(), attrs * sizeof(float), weights, attrs,
                                                  nullptr, want, 1.0f, meshopt_SimplifyPermissive, nullptr);
      if (got > want * 5 / 4) got = meshopt_simplifySloppy(lod.data(), ix.data(), ix.size(), &p[0].x, p.size(), sizeof(V), nullptr, want, 1.0f, nullptr);
      const uint32_t count = uint32_t(got);
      std::fwrite(&count, 4, 1, f), std::fwrite(lod.data(), 4, got, f);
    }
    std::fclose(f);
  }
  std::printf("%s: %zu triangles, %zu vertices; %zu patches in %d levels, the coarsest %u triangles\n", argv[2], ix.size() / 3, order.size(), made.size(), levels, made[0].p.tris);
  return 0;
}

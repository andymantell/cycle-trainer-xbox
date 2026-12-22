#include "water_sheet.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "threads.h"

void waterSheet(const WaterSheetSpec& w, Soup& out) {
  const int nx = std::max(2, int(std::ceil((w.maxX - w.minX) / w.step)) + 1);
  const int nz = std::max(2, int(std::ceil((w.maxZ - w.minZ) / w.step)) + 1);
  const float dx = (w.maxX - w.minX) / float(nx - 1), dz = (w.maxZ - w.minZ) / float(nz - 1);
  const size_t n = size_t(nx) * size_t(nz);
  auto at = [&](int x, int z) { return size_t(z) * size_t(nx) + size_t(x); };
  auto px = [&](int x) { return x == nx - 1 ? w.maxX : w.minX + dx * float(x); };
  auto pz = [&](int z) { return z == nz - 1 ? w.maxZ : w.minZ + dz * float(z); };

  std::vector<float> h(n);
  parallelRows(nz, [&](int z) {
    for (int x = 0; x < nx; x++) h[at(x, z)] = w.land(px(x), pz(z)) - w.level;
  });

  // The nearest bit of shoreline to each vertex: where the land crosses
  // the water's level on the way to a neighbour, handed on from vertex to
  // vertex in two sweeps each way (a vector distance transform).
  struct Seed {
    float x = 0, z = 0, steep = 0;
    bool any = false;
  };
  std::vector<Seed> shore(n);
  auto distTo = [&](const Seed& s, int x, int z) { return s.any ? std::hypot(px(x) - s.x, pz(z) - s.z) : 1e9f; };
  static const int kN8[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  parallelRows(nz, [&](int z) {
    for (int x = 0; x < nx; x++) {
      const float a = h[at(x, z)];
      for (const auto& d : kN8) {
        const int qx = x + d[0], qz = z + d[1];
        if (qx < 0 || qz < 0 || qx >= nx || qz >= nz) continue;
        const float b = h[at(qx, qz)];
        if ((a < 0) == (b < 0)) continue;
        const float f = a / (a - b), len = std::hypot(dx * float(d[0]), dz * float(d[1]));
        const Seed s{px(x) + (px(qx) - px(x)) * f, pz(z) + (pz(qz) - pz(z)) * f, std::fabs(a - b) / len, true};
        Seed& mine = shore[at(x, z)];
        if (distTo(s, x, z) < distTo(mine, x, z)) mine = s;
      }
    }
  });
  auto take = [&](int x, int z, int ox, int oz) {
    if (ox < 0 || oz < 0 || ox >= nx || oz >= nz) return;
    const Seed& s = shore[at(ox, oz)];
    if (distTo(s, x, z) < distTo(shore[at(x, z)], x, z)) shore[at(x, z)] = s;
  };
  for (int pass = 0; pass < 2; pass++) {
    for (int z = 0; z < nz; z++) {
      for (int x = 0; x < nx; x++) take(x, z, x - 1, z), take(x, z, x - 1, z - 1), take(x, z, x, z - 1), take(x, z, x + 1, z - 1);
      for (int x = nx - 1; x >= 0; x--) take(x, z, x + 1, z);
    }
    for (int z = nz - 1; z >= 0; z--) {
      for (int x = nx - 1; x >= 0; x--) take(x, z, x + 1, z), take(x, z, x + 1, z + 1), take(x, z, x, z + 1), take(x, z, x - 1, z + 1);
      for (int x = 0; x < nx; x++) take(x, z, x - 1, z);
    }
  }

  // Each body of water by itself: as open as it is wide (its furthest
  // point from any shore), or, running off the stage, the sea.
  std::vector<float> open(n, 0);
  {
    std::vector<uint8_t> seen(n, 0);
    std::vector<size_t> body;
    for (size_t k0 = 0; k0 < n; k0++) {
      if (seen[k0] || h[k0] >= 0) continue;
      body.assign(1, k0);
      seen[k0] = 1;
      float wide = 0;
      bool off = false;
      for (size_t i = 0; i < body.size(); i++) {
        const int x = int(body[i] % size_t(nx)), z = int(body[i] / size_t(nx));
        wide = std::max(wide, std::min(distTo(shore[body[i]], x, z), 250.0f));
        off |= x == 0 || z == 0 || x == nx - 1 || z == nz - 1;
        for (int d = 0; d < 4; d++) {
          const int qx = x + kN8[d][0], qz = z + kN8[d][1];
          if (qx < 0 || qz < 0 || qx >= nx || qz >= nz) continue;
          const size_t q = at(qx, qz);
          if (!seen[q] && h[q] < 0) seen[q] = 1, body.push_back(q);
        }
      }
      float o = std::clamp(wide / 220, kStillWater, 0.6f);
      if (off) o = w.sea ? 1.0f : std::max(o, 0.4f);
      for (size_t k : body) open[k] = o;
    }
    // (The land's vertices take their wettest neighbour's, so it's the same up to the shore.)
    std::vector<float> wet = open;
    for (int z = 0; z < nz; z++)
      for (int x = 0; x < nx; x++) {
        if (open[at(x, z)] > 0) continue;
        float o = kStillWater;
        for (const auto& d : kN8) {
          const int qx = x + d[0], qz = z + d[1];
          if (qx >= 0 && qz >= 0 && qx < nx && qz < nz) o = std::max(o, open[at(qx, qz)]);
        }
        wet[at(x, z)] = o;
      }
    open.swap(wet);
  }
  // A beach where the land comes up out of the water gently. Evened out along the shore.
  std::vector<float> beach(n), tmp(n);
  for (size_t k = 0; k < n; k++) beach[k] = shore[k].any ? 1 - std::clamp((shore[k].steep - w.beachAll) / (w.beachNone - w.beachAll), 0.0f, 1.0f) : 0.0f;
  for (int pass = 0; pass < 3; pass++) {
    parallelRows(nz, [&](int z) {
      for (int x = 0; x < nx; x++) {
        float s = 0;
        for (int b = -1; b <= 1; b++)
          for (int a = -1; a <= 1; a++) s += beach[at(std::clamp(x + a, 0, nx - 1), std::clamp(z + b, 0, nz - 1))];
        tmp[at(x, z)] = s / 9;
      }
    });
    beach.swap(tmp);
  }

  auto info = [&](int x, int z) {
    const size_t k = at(x, z);
    const float d = std::min(distTo(shore[k], x, z), kShoreFar);
    return Vector3{h[k] < 0 ? d : -d, open[k], d < kShoreFar ? beach[k] : 0.0f};
  };
  auto quad = [&](Vector3 a, Vector3 b, Vector3 c, Vector3 d, Vector3 ia, Vector3 ib, Vector3 ic, Vector3 id) {
    out.quad(a, b, c, d, w.colour);
    const size_t m = out.pos.size();
    out.nrm.resize(m, Vector3{0, 0, 0});  // (none on it yet: the first)
    const Vector3 v[6] = {ia, ib, ic, ia, ic, id};
    for (size_t i = 0; i < 6; i++) out.nrm[m - 6 + i] = v[i];
  };
  auto p = [&](float x, float z) { return Vector3{x, w.level, z}; };
  // Over the block, where any corner is under water, or near enough over
  // it that the ground between could dip under.
  // Out where it's all alike (deep, far from any shore), a square of cells
  // is drawn as a fan from its middle to every vertex round its rim: a
  // fraction of the triangles, and no vertex of a neighbour's part-way
  // along an edge for a crack to open at.
  std::vector<uint8_t> done(n, 0);
  for (int size : {32, 16, 8, 4})
    for (int z0 = 0; z0 + size < nz; z0 += size)
      for (int x0 = 0; x0 + size < nx; x0 += size) {
        if (done[at(x0, z0)]) continue;
        const Vector3 all = info(x0, z0);
        bool same = all.x >= kShoreFar;
        for (int z = z0; same && z <= z0 + size; z++)
          for (int x = x0; same && x <= x0 + size; x++) {
            const Vector3 i = info(x, z);
            same = i.x == all.x && i.y == all.y && h[at(x, z)] < 0;
          }
        if (!same) continue;
        for (int z = z0; z < z0 + size; z++)
          for (int x = x0; x < x0 + size; x++) done[at(x, z)] = 1;
        const Vector3 mid = p(px(x0 + size / 2), pz(z0 + size / 2));
        auto fan = [&](Vector3 a, Vector3 b) {
          out.tri(mid, a, b, w.colour);
          out.nrm.resize(out.pos.size(), Vector3{0, 0, 0});
          for (size_t i = out.nrm.size() - 3; i < out.nrm.size(); i++) out.nrm[i] = all;
        };
        for (int i = 0; i < size; i++) {
          fan(p(px(x0 + i), pz(z0)), p(px(x0 + i + 1), pz(z0)));
          fan(p(px(x0 + size), pz(z0 + i)), p(px(x0 + size), pz(z0 + i + 1)));
          fan(p(px(x0 + i + 1), pz(z0 + size)), p(px(x0 + i), pz(z0 + size)));
          fan(p(px(x0), pz(z0 + i + 1)), p(px(x0), pz(z0 + i)));
        }
      }
  for (int z = 0; z + 1 < nz; z++)
    for (int x = 0; x + 1 < nx; x++) {
      if (done[at(x, z)]) continue;
      if (std::min({h[at(x, z)], h[at(x + 1, z)], h[at(x, z + 1)], h[at(x + 1, z + 1)]}) > 2.5f) continue;
      quad(p(px(x), pz(z)), p(px(x + 1), pz(z)), p(px(x + 1), pz(z + 1)), p(px(x), pz(z + 1)), info(x, z), info(x + 1, z),
           info(x + 1, z + 1), info(x, z + 1));
    }
  if (w.alone) return;
  // Beyond it, a strip outward from each edge vertex to the next, and the
  // four corners: open water, whatever is at the block's edge.
  const Vector3 off{kShoreFar, w.sea ? 1.0f : 0.4f, 0};
  for (int x = 0; x + 1 < nx; x++) {
    quad(p(px(x), w.farZ0), p(px(x + 1), w.farZ0), p(px(x + 1), w.minZ), p(px(x), w.minZ), off, off, info(x + 1, 0), info(x, 0));
    quad(p(px(x), w.maxZ), p(px(x + 1), w.maxZ), p(px(x + 1), w.farZ1), p(px(x), w.farZ1), info(x, nz - 1), info(x + 1, nz - 1), off, off);
  }
  for (int z = 0; z + 1 < nz; z++) {
    quad(p(w.farX0, pz(z)), p(w.minX, pz(z)), p(w.minX, pz(z + 1)), p(w.farX0, pz(z + 1)), off, info(0, z), info(0, z + 1), off);
    quad(p(w.maxX, pz(z)), p(w.farX1, pz(z)), p(w.farX1, pz(z + 1)), p(w.maxX, pz(z + 1)), info(nx - 1, z), off, off, info(nx - 1, z + 1));
  }
  quad(p(w.farX0, w.farZ0), p(w.minX, w.farZ0), p(w.minX, w.minZ), p(w.farX0, w.minZ), off, off, info(0, 0), off);
  quad(p(w.maxX, w.farZ0), p(w.farX1, w.farZ0), p(w.farX1, w.minZ), p(w.maxX, w.minZ), off, off, off, info(nx - 1, 0));
  quad(p(w.farX0, w.maxZ), p(w.minX, w.maxZ), p(w.minX, w.farZ1), p(w.farX0, w.farZ1), off, info(0, nz - 1), off, off);
  quad(p(w.maxX, w.maxZ), p(w.farX1, w.maxZ), p(w.farX1, w.farZ1), p(w.maxX, w.farZ1), info(nx - 1, nz - 1), off, off, off);
}

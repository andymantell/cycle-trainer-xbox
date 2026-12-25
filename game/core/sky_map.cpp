#include "sky_map.h"

#include <algorithm>
#include <cmath>

#include "terrain.h"

bool gSkyField = true;

float SkyMap::landAt(float x, float z) const {
  const float i = std::clamp((x - x0) / spanX * kLand - 0.5f, 0.0f, float(kLand - 1)), j = std::clamp((z - z0) / spanZ * kLand - 0.5f, 0.0f, float(kLand - 1));
  const int a = std::min(int(i), kLand - 2), b = std::min(int(j), kLand - 2);
  const float u = i - float(a), v = j - float(b);
  const float* p = &land[size_t(b) * kLand + size_t(a)];
  return (p[0] * (1 - u) + p[1] * u) * (1 - v) + (p[kLand] * (1 - u) + p[kLand + 1] * u) * v;
}

Vector4 skySeen(const SkyMap& m, float x, float y, float z) {
  constexpr int kWays = 12;
  Vector4 v{0, 0, 0, 0};
  const float cell = std::max(m.spanX, m.spanZ) / SkyMap::kLand;
  for (int k = 0; k < kWays; k++) {
    const float a = (float(k) + 0.5f) * 2 * PI / kWays, cx = std::cos(a), cz = std::sin(a);
    float rise = 0;  // the skyline's, that way: its tangent
    for (float d = cell; d < 2600; d *= 1.5f) {
      const float px = x + cx * d, pz = z + cz * d;
      if (px < m.x0 || pz < m.z0 || px > m.x0 + m.spanX || pz > m.z0 + m.spanZ) break;
      rise = std::max(rise, (m.landAt(px, pz) - y) / d);
    }
    // The sky from there up to overhead: a slice of the sphere 1 / kWays
    // round, its share (1 - sin e) / 2; its moments, level and up.
    const float s = rise / std::sqrt(1 + rise * rise), e = std::atan(rise);
    const float level = (PI / 2 - e - s * std::sqrt(1 - s * s)) / 4, up = (1 - s * s) / 4;
    v.x += (1 - s) / 2, v.y += 2 * level * cx, v.z += 2 * up, v.w += 2 * level * cz;
  }
  return {v.x / kWays, v.y / kWays, v.z / kWays, v.w / kWays};
}

SkyMap buildSkyMap(const Terrain& t) {
  SkyMap m;
  constexpr int L = SkyMap::kLand, S = SkyMap::kSky;
  m.x0 = t.minX - SkyMap::kPast, m.z0 = t.minZ - SkyMap::kPast;
  m.spanX = t.maxX - t.minX + 2 * SkyMap::kPast, m.spanZ = t.maxZ - t.minZ + 2 * SkyMap::kPast;
  const float dx = m.spanX / L, dz = m.spanZ / L;
  m.land.resize(size_t(L) * L);
  std::vector<char> known(m.land.size(), 0);
  for (int j = 0; j < L; j++)
    for (int i = 0; i < L; i++) {
      const float x = m.x0 + (float(i) + 0.5f) * dx, z = m.z0 + (float(j) + 0.5f) * dz;
      // (Past the block: its edge, until the land beyond is laid over it.)
      const size_t k = size_t(j) * L + size_t(i);
      known[k] = t.inside(x, z);
      m.land[k] = std::max(t.heightAt(std::clamp(x, t.minX, t.maxX), std::clamp(z, t.minZ, t.maxZ)), t.waterY);
    }
  // The land beyond the block, from its own triangles.
  for (const Soup* s : t.skirtSoup().soups())
    for (size_t n = 0; n + 2 < s->pos.size(); n += 3) {
      const Vector3 &a = s->pos[n], &b = s->pos[n + 1], &c = s->pos[n + 2];
      const float ax = (a.x - m.x0) / dx - 0.5f, az = (a.z - m.z0) / dz - 0.5f, bx = (b.x - m.x0) / dx - 0.5f, bz = (b.z - m.z0) / dz - 0.5f,
                  cx = (c.x - m.x0) / dx - 0.5f, cz = (c.z - m.z0) / dz - 0.5f;
      const float area = (bx - ax) * (cz - az) - (cx - ax) * (bz - az);
      if (std::fabs(area) < 1e-6f) continue;
      const float loX = std::min({ax, bx, cx}), hiX = std::max({ax, bx, cx}), loZ = std::min({az, bz, cz}), hiZ = std::max({az, bz, cz});
      if (hiX < 0 || hiZ < 0 || loX > float(L - 1) || loZ > float(L - 1)) continue;
      const int i0 = std::max(0, int(std::ceil(loX))), i1 = std::min(L - 1, int(std::floor(hiX)));
      const int j0 = std::max(0, int(std::ceil(loZ))), j1 = std::min(L - 1, int(std::floor(hiZ)));
      for (int j = j0; j <= j1; j++)
        for (int i = i0; i <= i1; i++) {
          const size_t k = size_t(j) * L + size_t(i);
          if (known[k]) continue;
          const float u = ((float(i) - ax) * (cz - az) - (cx - ax) * (float(j) - az)) / area;
          const float v = ((bx - ax) * (float(j) - az) - (float(i) - ax) * (bz - az)) / area;
          if (u < -1e-4f || v < -1e-4f || u + v > 1.0002f) continue;
          m.land[k] = std::max(a.y + (b.y - a.y) * u + (c.y - a.y) * v, t.waterY);
        }
    }
  m.sky.resize(size_t(S) * S);
  for (int j = 0; j < S; j++)
    for (int i = 0; i < S; i++) {
      const float x = m.x0 + (float(i) + 0.5f) * m.spanX / S, z = m.z0 + (float(j) + 0.5f) * m.spanZ / S;
      Vector4 v = skySeen(m, x, m.landAt(x, z) + 1, z);
      // Nothing is known past the map's sides: open sky by there.
      const float in = std::clamp(float(std::min({i, j, S - 1 - i, S - 1 - j})) / 8.0f, 0.0f, 1.0f);
      m.sky[size_t(j) * S + size_t(i)] = {0.5f + (v.x - 0.5f) * in, v.y * in, 0.5f + (v.z - 0.5f) * in, v.w * in};
    }
  return m;
}

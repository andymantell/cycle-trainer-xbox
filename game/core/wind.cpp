#include "wind.h"

#include <algorithm>
#include <cmath>

#include "lighting.h"
#include "terrain.h"

namespace {
using std::sin;
inline float saturate(float x) { return std::clamp(x, 0.0f, 1.0f); }
#include "../d3d12/wind_field.hlsli"

constexpr float kFull = 1.6f;  // what a cell's 255 stands for (wind.hlsli windCell)
constexpr uint16_t kOpen = 159 | 159 << 8;  // the open wind, no more or less

float ramp(float e0, float e1, float x) {
  const float t = saturate((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}
uint16_t packed(float v) { return uint16_t(std::lround(std::clamp(v / kFull, 0.0f, 1.0f) * 255)); }
}  // namespace

bool gOneWind = true;

Vector2 windToward(const Course&) { return {0.8f, 0.6f}; }

float windUsual(BiomeId b) {
  switch (b) {
    case BiomeId::Moor: case BiomeId::CoastPath: return 8;     // open tops, a sea wind
    case BiomeId::Dunes: case BiomeId::Winter: return 6.5f;
    case BiomeId::Coast: case BiomeId::Fjord: return 5.5f;
    case BiomeId::Tuscany: case BiomeId::Sakura: case BiomeId::Neon: return 4;
    case BiomeId::Rainforest: return 3;                        // still air under the canopy
    case BiomeId::Canyon: case BiomeId::Volcano: case BiomeId::Savanna: case BiomeId::Spring: return 4.5f;
    default: return 5;  // Alpine, Autumn, Provence
  }
}

WindNow windFor(const Course& c, WeatherKind w, float along) {
  WindNow n;
  n.toward = windToward(c);
  float k = 1;
  switch (w) {
    case WeatherKind::Morning: k = 0.35f; break;  // (mist lies in still air)
    case WeatherKind::Evening: k = 0.7f; break;
    case WeatherKind::Overcast: k = 1.1f; break;
    case WeatherKind::Showers: k = 1.35f, n.gust = 0.6f; break;
    case WeatherKind::AfterRain: k = 0.9f; break;
    default: break;
  }
  if (gWeatherFronts > 0 && !std::isnan(along) && weatherHasFront(w)) {
    // A shower that arrives (weather.h Front): the air goes light as it
    // comes near, then its gust front, the cold air spilling out from under
    // it, gets there a kilometre or so before the rain; a steady blow in
    // the rain, easing once it has gone.
    const float lead = frontLead(w, std::clamp(along, 0.0f, 1.0f));
    const float hush = ramp(-5000, -2600, lead) * (1 - ramp(-2200, -1300, lead));
    const float gustFront = ramp(-2200, -1300, lead) * (1 - ramp(-200, 1400, lead));
    const float in = ramp(-1200, 600, lead) * (1 - ramp(kFrontDepth - 800, kFrontDepth + 1500, lead));
    k = 0.9f - 0.4f * hush + 1.1f * gustFront + 0.45f * in * (1 - gustFront);
    n.gust = 0.5f + 0.25f * gustFront + 0.1f * in * (1 - gustFront);
  }
  n.speed = windUsual(c.biome) * k;
  return n;
}

uint16_t WindMap::cell(int i, int j) const {
  if (cells.empty()) return kOpen;
  return cells[size_t(std::clamp(j, 0, nz - 1)) * size_t(nx) + size_t(std::clamp(i, 0, nx - 1))];
}

Vector2 WindMap::at(float x, float z) const {
  const float u = (x - x0) / kCell - 0.5f, v = (z - z0) / kCell - 0.5f;
  const int i = int(std::floor(u)), j = int(std::floor(v));
  const float f = u - float(i), g = v - float(j);
  const uint16_t a = cell(i, j), b = cell(i + 1, j), c = cell(i, j + 1), d = cell(i + 1, j + 1);
  auto mix = [&](int shift) {
    auto of = [&](uint16_t q) { return float((q >> shift) & 255) * (kFull / 255); };
    return (of(a) * (1 - f) + of(b) * f) * (1 - g) + (of(c) * (1 - f) + of(d) * f) * g;
  };
  return {mix(0), mix(8)};
}

void WindMap::window(float x, float z, uint32_t out[kWindow * kWindow / 2], float corner[2]) const {
  const int i0 = int(std::floor((x - x0) / kCell + 0.5f)) - kWindow / 2, j0 = int(std::floor((z - z0) / kCell + 0.5f)) - kWindow / 2;
  corner[0] = x0 + float(i0) * kCell, corner[1] = z0 + float(j0) * kCell;
  for (int j = 0; j < kWindow; j++)
    for (int i = 0; i < kWindow; i += 2)
      out[(j * kWindow + i) / 2] = uint32_t(cell(i0 + i, j0 + j)) | uint32_t(cell(i0 + i + 1, j0 + j)) << 16;
}

WindMap buildWindMap(const Terrain& t, const std::vector<Vector2>& trees, Vector2 toward) {
  WindMap m;
  constexpr float C = WindMap::kCell;
  m.x0 = std::floor(t.minX / C) * C, m.z0 = std::floor(t.minZ / C) * C;
  m.nx = std::max(1, int(std::ceil((t.maxX - m.x0) / C))), m.nz = std::max(1, int(std::ceil((t.maxZ - m.z0) / C)));
  const size_t n = size_t(m.nx) * size_t(m.nz);
  // The land by cells (the water's face, not its bed), and how thick the woods are.
  std::vector<float> land(n), wood(n);
  for (int j = 0; j < m.nz; j++)
    for (int i = 0; i < m.nx; i++) {
      const float x = std::clamp(m.x0 + (float(i) + 0.5f) * C, t.minX, t.maxX), z = std::clamp(m.z0 + (float(j) + 0.5f) * C, t.minZ, t.maxZ);
      land[size_t(j) * size_t(m.nx) + size_t(i)] = std::max(t.heightAt(x, z), t.waterY);
    }
  for (const Vector2& p : trees) {
    const int i = int(std::floor((p.x - m.x0) / C)), j = int(std::floor((p.y - m.z0) / C));
    if (i >= 0 && j >= 0 && i < m.nx && j < m.nz) wood[size_t(j) * size_t(m.nx) + size_t(i)] += 1;
  }
  for (float& w : wood) w = 1 - std::exp(-w / 8);  // (a closed wood has some 20 to 40 a cell)
  auto look = [&](const std::vector<float>& f, float i, float j) {
    i = std::clamp(i, 0.0f, float(m.nx - 1)), j = std::clamp(j, 0.0f, float(m.nz - 1));
    const int a = std::min(int(i), std::max(m.nx - 2, 0)), b = std::min(int(j), std::max(m.nz - 2, 0));
    const int a1 = std::min(a + 1, m.nx - 1), b1 = std::min(b + 1, m.nz - 1);
    const float u = i - float(a), v = j - float(b);
    auto q = [&](int x, int z) { return f[size_t(z) * size_t(m.nx) + size_t(x)]; };
    return (q(a, b) * (1 - u) + q(a1, b) * u) * (1 - v) + (q(a, b1) * (1 - u) + q(a1, b1) * u) * v;
  };
  m.cells.resize(n);
  for (int j = 0; j < m.nz; j++)
    for (int i = 0; i < m.nx; i++) {
      const float h = land[size_t(j) * size_t(m.nx) + size_t(i)];
      // `d` cells up the wind.
      auto up = [&](const std::vector<float>& f, float d) { return look(f, float(i) - toward.x * d, float(j) - toward.y * d); };
      // In the lee of a hill: how steeply the land up the wind stands over it.
      float steep = 0;
      for (int d = 1; d <= 14; d++) steep = std::max(steep, (up(land, float(d)) - h - 2) / (float(d) * C));
      // On a crest: standing over the land before and behind.
      const float over = (h - 0.25f * (up(land, 3) + up(land, 6) + up(land, -3) + up(land, -6))) / (4 * C);
      const float open = (1 - 0.65f * ramp(0.05f, 0.35f, steep)) * (1 + std::clamp(over * 2.5f, 0.0f, 0.5f));
      // Among the trees, and just behind them.
      const float still = std::max({up(wood, 0), 0.7f * up(wood, 1), 0.4f * up(wood, 2)});
      m.cells[size_t(j) * size_t(m.nx) + size_t(i)] = uint16_t(packed(open) | packed(open * (1 - 0.7f * still)) << 8);
    }
  return m;
}

float windGust(const WindNow& w, float x, float z, float t) {
  return windGustAt(x * w.toward.x + z * w.toward.y, z * w.toward.x - x * w.toward.y, t);
}

Vector2 windSpeeds(const WindNow& w, const WindMap* map, float x, float z, float t) {
  const Vector2 get = map ? map->at(x, z) : Vector2{1, 1};
  const float s = w.speed * windFactor(w.gust, windGust(w, x, z, t));
  return {s * get.x, s * get.y};
}

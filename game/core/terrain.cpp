#include "terrain.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>
#include <tuple>
#include <climits>
#include <unordered_map>

#include "biome.h"
#include "material.h"
#include "erosion.h"
#include "noise.h"
#include "place.h"
#include "shapes.h"
#include "threads.h"
#include "water_sheet.h"

namespace {

Color hex(unsigned v) { return {(unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v, 255}; }

// The far land's rings, each this many times further out than the last where
// it's worn (erosion.h; 1.15 where it isn't, as before).
constexpr float kSkirtGrowWorn = 1.06f;
// How the land is worn (erosion.h) in a biome: old rounded country (moor,
// fells, farmland) only gently, its gullies shallow and their sides
// grassed over; mountains (the Alps, the fjords) cut deep. (At the
// mountains' depth the moor's hillsides had 20 m gullies with 50 degree
// sides, and its walls couldn't cross them.)
static ErosionParams wornFor(const Biome& B) {
  ErosionParams p;
  if (B.heath || B.fields || B.fells) p.depth *= 0.4f;
  return p;
}
Color mix(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto m = [t](unsigned char x, unsigned char y) { return (unsigned char)std::lround(x + (y - x) * t); };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), 255};
}

void boxBlur(std::vector<float>& v, int nx, int nz, int r) {
  std::vector<float> tmp(v.size());
  for (int pass = 0; pass < 3; pass++) {
    parallelRows(nz, [&](int z) {
      float s = 0;
      for (int k = -r; k <= r; k++) s += v[size_t(z * nx + std::clamp(k, 0, nx - 1))];
      for (int x = 0; x < nx; x++) {
        tmp[size_t(z * nx + x)] = s / float(2 * r + 1);
        s += v[size_t(z * nx + std::min(x + r + 1, nx - 1))] - v[size_t(z * nx + std::max(x - r, 0))];
      }
    });
    parallelRows(nx, [&](int x) {
      float s = 0;
      for (int k = -r; k <= r; k++) s += tmp[size_t(std::clamp(k, 0, nz - 1) * nx + x)];
      for (int z = 0; z < nz; z++) {
        v[size_t(z * nx + x)] = s / float(2 * r + 1);
        s += tmp[size_t(std::min(z + r + 1, nz - 1) * nx + x)] - tmp[size_t(std::max(z - r, 0) * nx + x)];
      }
    });
  }
}

struct Peak {
  float x, z, tip, r;
};

}  // namespace

float terrainCell(const Road& road, float length) {
  float rx0 = FLT_MAX, rx1 = -FLT_MAX, rz0 = FLT_MAX, rz1 = -FLT_MAX;
  for (float s = 0; s <= length; s += 4) {
    Vector3 p = road.at(s).pos;
    rx0 = std::min(rx0, p.x), rx1 = std::max(rx1, p.x);
    rz0 = std::min(rz0, p.z), rz1 = std::max(rz1, p.z);
  }
  const float margin = 100;
  return std::max(3.0f, std::sqrt((rx1 - rx0 + 2 * margin) * (rz1 - rz0 + 2 * margin) / 110000.0f));
}

void Coastline::locate(float x, float z, float* at, float* q, float* along) const {
  const int n = int(axis.size());
  auto d2 = [&](int i) {
    float dx = axis[size_t(i)].x - x, dz = axis[size_t(i)].z - z;
    return dx * dx + dz * dz;
  };
  // Coarse, then fine round the best: the axis is smooth, so its nearest
  // point is never far from the nearest of every eighth.
  int best = 0;
  float bd = FLT_MAX;
  for (int i = 0; i < n; i += 8)
    if (float d = d2(i); d < bd) bd = d, best = i;
  if (float d = d2(n - 1); d < bd) bd = d, best = n - 1;
  for (int i = std::max(0, best - 8); i <= std::min(n - 1, best + 8); i++)
    if (float d = d2(i); d < bd) bd = d, best = i;
  // Between it and the better neighbour, by projection.
  const Vector3 p = axis[size_t(best)];
  float f = float(best);
  int j = best + 1 < n ? best + 1 : best - 1;
  if (j >= 0) {
    Vector3 a = axis[size_t(std::min(best, j))], b = axis[size_t(std::max(best, j))];
    float ex = b.x - a.x, ez = b.z - a.z, len2 = std::max(1e-6f, ex * ex + ez * ez);
    float t = ((x - a.x) * ex + (z - a.z) * ez) / len2;
    if (best == 0 && t < 0 && j == 1) {
      if (along) *along = t * std::sqrt(len2);
    } else if (best == n - 1 && t > 1) {
      if (along) *along = (t - 1) * std::sqrt(len2);
    } else if (along) {
      *along = 0;
    }
    f = float(std::min(best, j)) + std::clamp(t, 0.0f, 1.0f);
  } else if (along) {
    *along = 0;
  }
  *at = f;
  int i0 = std::clamp(int(f), 0, n - 1), i1 = std::min(i0 + 1, n - 1);
  float w = f - float(i0);
  Vector3 o = Vector3Normalize(Vector3Lerp(out[size_t(i0)], out[size_t(i1)], w));
  Vector3 c = Vector3Lerp(axis[size_t(i0)], axis[size_t(i1)], w);
  *q = (x - c.x) * o.x + (z - c.z) * o.z;
  (void)p;
}

float Coastline::value(const std::vector<float>& v, float at) const {
  int n = int(v.size());
  at = std::clamp(at, 0.0f, float(n - 1));
  int i0 = int(at), i1 = std::min(i0 + 1, n - 1);
  return v[size_t(i0)] + (v[size_t(i1)] - v[size_t(i0)]) * (at - float(i0));
}

float Coastline::past(float x, float z) const {
  if (!on) return -FLT_MAX;
  float at, q;
  locate(x, z, &at, &q);
  return q - value(edge, at);
}

namespace {

// Lay out a stage's coastline (Coastline, terrain.h) from its trail.
// Which way a bridge's stream runs down its gully's floor, and where it
// starts. Water never runs uphill, so the way the floor falls: the bridge's
// own way was a coin toss, and a stream sent up its gully stopped at the
// first hollow (Andy, 2026-12-17: a bridge over a dry rocky bed; over a
// third of the bridges had no water under them). Where the line on the way
// to the bridge passes through a lake, the stream is the lake's outflow:
// it leaves the far shore at the lake's own level (so only where the floor
// beyond is barely over the lake: it can't climb). Of the two ways, the
// one whose water lies nearest the floor under the bridge. False if
// neither reaches it (the bridge sits on a rise, the land falling away
// both ways, or over the lake itself).
// cut: its banks 0.4 m over the water, less where the floor is barely
// over a lake: there it runs out into the lake at the lake's own level,
// rather than stopping short of it.
static float gullyCutAt(float floor, float waterY) { return std::clamp(floor - waterY - 0.15f, 0.05f, 0.4f); }
static bool gullyCourse(const std::vector<Terrain::GullyPt>& line, size_t mid, float waterY, bool* downOut, size_t* fromOut,
                        bool* outflowOut = nullptr) {
  const float kOutflowSlot = 1.5f;  // (how far under the floor an outflow's water may lie: a short cutting, no more)
  auto run = [&](bool down, size_t* from, float* below, bool* outflow) {
    const long n = long(line.size()), step = down ? 1 : -1;
    long i0 = down ? 0 : n - 1;
    float w = FLT_MAX;
    *outflow = false;
    for (long i = i0; i >= 0 && i < n; i += step) {
      w = std::min(w, line[size_t(i)].floor - gullyCutAt(line[size_t(i)].floor, waterY));
      if (w < waterY + 0.05f) {
        if (size_t(i) == mid) {
          // (Under the bridge it runs out into the lake: its water at the
          // lake's level there, unless the bridge is over the lake itself.)
          if (line[mid].floor < waterY) return false;
          *from = size_t(i0), *below = 0;
          return std::labs(long(mid) - i0) >= 3;
        }
        i0 = i + step, w = waterY + 0.15f, *outflow = true;  // (out of a lake on the way, at its level)
        continue;
      }
      if (size_t(i) == mid) {
        *from = size_t(i0), *below = line[mid].floor - gullyCutAt(line[mid].floor, waterY) - w;
        if (*outflow && *below > kOutflowSlot) return false;
        // (Long enough to be a stream, unless it's the short neck from a lake.)
        return std::labs(long(mid) - i0) >= (*outflow ? 3 : 8);
      }
    }
    return false;
  };
  size_t fromA = 0, fromB = 0;
  float belowA = FLT_MAX, belowB = FLT_MAX;
  bool outA = false, outB = false;
  const bool okA = run(true, &fromA, &belowA, &outA), okB = run(false, &fromB, &belowB, &outB);
  if (!okA && !okB) return false;
  *downOut = okA && (!okB || belowA <= belowB);
  *fromOut = *downOut ? fromA : fromB;
  if (outflowOut) *outflowOut = *downOut ? outA : outB;
  return true;
}

void buildCoast(Coastline& cl, const Road& road, const Landform& form, float waterY, uint32_t seed) {
  const int n = int(road.pts.size());
  if (n < 50) return;
  // The trail's broad line: its points smoothed over about 360 m, three
  // times (near enough a Gaussian), the ends held.
  std::vector<float> sx(static_cast<size_t>(n)), sz(static_cast<size_t>(n)), tmp(static_cast<size_t>(n));
  for (int i = 0; i < n; i++) sx[size_t(i)] = road.pts[size_t(i)].pos.x, sz[size_t(i)] = road.pts[size_t(i)].pos.z;
  const int W = std::min(180, n / 4);
  for (std::vector<float>* v : {&sx, &sz})
    for (int pass = 0; pass < 3; pass++) {
      std::vector<double> sum(static_cast<size_t>(n) + 1, 0);
      for (int i = 0; i < n; i++) sum[size_t(i) + 1] = sum[size_t(i)] + (*v)[size_t(i)];
      for (int i = 0; i < n; i++) {
        int a = std::max(0, i - W), b = std::min(n - 1, i + W);
        tmp[size_t(i)] = float((sum[size_t(b) + 1] - sum[size_t(a)]) / double(b - a + 1));
      }
      v->swap(tmp);
    }
  const int st = int(cl.step);
  const int m = (n - 1) / st + 1;
  cl.axis.resize(size_t(m)), cl.out.resize(size_t(m));
  for (int i = 0; i < m; i++) cl.axis[size_t(i)] = {sx[size_t(i * st)], 0, sz[size_t(i * st)]};
  // The sea on the outside of the stage's arc: the side its middle bulges to.
  Vector3 a = cl.axis.front(), b = cl.axis.back(), mid = cl.axis[size_t(m / 2)];
  Vector3 chord = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
  float bulge = (mid.x - a.x) * -chord.z + (mid.z - a.z) * chord.x;  // + to the chord's right
  float side = std::fabs(bulge) > 20 ? (bulge > 0 ? 1.0f : -1.0f) : (hash01(1, 2, seed + 207) < 0.5f ? -1.0f : 1.0f);
  for (int i = 0; i < m; i++) {
    Vector3 p = cl.axis[size_t(std::max(0, i - 1))], q = cl.axis[size_t(std::min(m - 1, i + 1))];
    Vector3 f = Vector3Normalize({q.x - p.x, 0, q.z - p.z});
    cl.out[size_t(i)] = {-f.z * side, 0, f.x * side};
  }
  // How far seaward of the axis the trail goes (its furthest within 12 m
  // either way: a switchback's outer bends), and its height (the highest).
  std::vector<float> reach(static_cast<size_t>(m), -FLT_MAX), high(static_cast<size_t>(m), -FLT_MAX);
  for (int j = 0; j < n; j++) {
    int i = std::clamp(j / st, 0, m - 1);
    const Vector3 p = road.pts[size_t(j)].pos;
    float q = (p.x - cl.axis[size_t(i)].x) * cl.out[size_t(i)].x + (p.z - cl.axis[size_t(i)].z) * cl.out[size_t(i)].z;
    for (int k = std::max(0, i - 12 / st); k <= std::min(m - 1, i + 12 / st); k++) {
      reach[size_t(k)] = std::max(reach[size_t(k)], q);
      high[size_t(k)] = std::max(high[size_t(k)], p.y);
    }
  }
  cl.trail = reach;
  // The trail's height against its average over 600 m: where it dips,
  // it's coming down a combe to a cove; where it rises, onto a headland.
  std::vector<float> dip(static_cast<size_t>(m), 0);
  for (int i = 0; i < m; i++) {
    float sum = 0;
    int c = 0;
    for (int k = std::max(0, i - 300 / st); k <= std::min(m - 1, i + 300 / st); k += 2) sum += high[size_t(k)], c++;
    dip[size_t(i)] = sum / float(c) - high[size_t(i)];
  }
  cl.edge.resize(size_t(m)), cl.top.resize(size_t(m)), cl.beach.resize(size_t(m));
  cl.fall.resize(size_t(m)), cl.harbour.resize(size_t(m));
  for (int i = 0; i < m; i++) {
    float s = float(i * st);
    float above = std::max(0.0f, high[size_t(i)] - waterY);
    // Headlands and coves take turns along the coast, a few hundred metres
    // each: out on a headland the cliff edge stands well off the trail
    // (a point to ride round); in a cove the cliffs are lower, and there's
    // sand at their foot. Mostly by the lie of the trail (a cove where it
    // dips, a headland where it climbs), some by chance.
    float lie = 0.65f * std::clamp(-dip[size_t(i)] / 14.0f, -1.0f, 1.0f) + 0.45f * fbm(s / 420.0f, 0.5f, seed + 201, 2);
    float head = smoothstep(0.22f, 0.5f, lie), cove = smoothstep(0.05f, 0.3f, -lie);
    float tall = 0.5f + 0.5f * fbm(s / 300.0f, 2.5f, seed + 203, 2);
    float top = std::min(above, (16 + 46 * tall) * (1 - 0.5f * cove));
    float gap = 3 + 4 * (0.5f + 0.5f * fbm(s / 60.0f, 4.5f, seed + 205, 2)) + head * (12 + 28 * tall);
    // A wood wants its sheltered combe: there the cliffs stand further off.
    const float rs = s - road.lead;
    gap += 15 * form.weight(Setting::Woods, rs);
    float fall = 0.7f;  // down to the bench at the cliff top at 35 degrees
    // A village on the coast is a fishing village, down at a cove: its
    // street on the level by the trail, then its cottages stepping down a
    // gentler slope (about 17 degrees) to the harbour, only a few metres
    // over the water, with sand in front of it.
    const float vil = form.weight(Setting::Village, rs);
    if (vil > 0) {
      top += (std::min(above, 3.5f) - top) * vil;
      fall += (0.4f - fall) * vil;
      gap += (20 - gap) * vil;
      cove = std::max(cove, vil);
      head *= 1 - vil;
    }
    float slope = std::max(0.0f, above - top) / fall;
    // Zawns and little points: the edge never runs as a smooth line.
    float jag = 6 * fbm(s / 28.0f, 6.5f, seed + 209, 2) * (1 - vil);
    cl.edge[size_t(i)] = reach[size_t(i)] + std::max(6.0f, gap + slope + jag);
    cl.top[size_t(i)] = top;
    cl.fall[size_t(i)] = fall;
    cl.harbour[size_t(i)] = vil;
    cl.beach[size_t(i)] = std::max(cove, 1 - smoothstep(4, 11, top));
  }
  // A fishing village's cove is a cove: headlands stand out either side
  // of it, further out than its harbour, and fall back to the ordinary
  // line over a couple of hundred metres. (Its long gentle slope would
  // otherwise push it out to sea as a point.)
  {
    const std::vector<float> e0 = cl.edge;
    const int win = 200 / st;
    for (int i = 0; i < m; i++) {
      if (cl.harbour[size_t(i)] > 0.95f) continue;
      float deep = -1, near = 1e9f;
      for (int k = std::max(0, i - win); k <= std::min(m - 1, i + win); k++) {
        if (cl.harbour[size_t(k)] < 0.95f) continue;
        deep = std::max(deep, e0[size_t(k)] - reach[size_t(k)]);
        near = std::min(near, float(std::abs(k - i) * st));
      }
      if (deep < 0) continue;
      const float w = 1 - smoothstep(20.0f, 200.0f, near);
      cl.edge[size_t(i)] = std::max(cl.edge[size_t(i)], reach[size_t(i)] + w * (deep + 35));
      cl.beach[size_t(i)] = std::min(cl.beach[size_t(i)], 1 - w);
    }
  }
  // Smooth the edge over ±12 m, so the cliff line bends rather than kinks.
  for (int pass = 0; pass < 2; pass++) {
    std::vector<float> e = cl.edge;
    for (int i = 0; i < m; i++) {
      float s = 0;
      int c = 0;
      for (int k = std::max(0, i - 3); k <= std::min(m - 1, i + 3); k++) s += e[size_t(k)], c++;
      cl.edge[size_t(i)] = std::max(s / float(c), cl.trail[size_t(i)] + 6);
    }
  }
  // Sea stacks off the headlands: pillars the sea has cut off the point.
  for (int i = 0; i < m; i += 150 / st) {
    float s = float(i * st), r = hash01(i, 3, seed + 219);
    float lie = 0.65f * std::clamp(-dip[size_t(i)] / 14.0f, -1.0f, 1.0f) + 0.45f * fbm(s / 420.0f, 0.5f, seed + 201, 2);
    if (lie < 0.15f || r > 0.6f || cl.top[size_t(i)] < 12) continue;
    float top = cl.top[size_t(i)], off = cl.edge[size_t(i)] + 8 + 0.3f * top + 30 * hash01(i, 4, seed + 219);
    Vector3 p = Vector3Add(cl.axis[size_t(i)], Vector3Scale(cl.out[size_t(i)], off));
    cl.stacks.push_back({p.x, waterY + top * (0.55f + 0.35f * hash01(i, 5, seed + 219)), p.z});
    cl.stackR.push_back(4 + 6 * hash01(i, 6, seed + 219));
  }
  cl.on = true;
}

}  // namespace

Terrain::Terrain(const Course& c, const Road& road, bool smooth_, const Landform* plan) : smooth(smooth_) {
  const uint32_t seed = c.seed;
  const float halfW = road.width / 2;
  halfW_ = halfW;
  const bool trail = c.bike == Bike::Mtb;
  const Biome& B = biome(c.biome);
  frozen = B.frozen;
  // The mountains' crests: ridged peaks, or (Lapland's fells) low smooth
  // domes, worn round by the ice, with broad shoulders and saddles between.
  auto crests = [&](float x, float z, uint32_t sd, int oct) {
    if (!B.fells) return ridged(x, z, sd, oct);
    float f = std::clamp(0.5f + 0.8f * fbm(x * 0.8f, z * 0.8f, sd, 3), 0.0f, 1.0f);
    return f * f * (3 - 2 * f);
  };

  // The block: the course's own road plus a margin. The run-in and run-out
  // carry the road off the edges.
  float rx0 = FLT_MAX, rx1 = -FLT_MAX, rz0 = FLT_MAX, rz1 = -FLT_MAX, ry0 = FLT_MAX, ry1 = -FLT_MAX;
  for (float s = 0; s <= c.length; s += 4) {
    Vector3 p = road.at(s).pos;
    rx0 = std::min(rx0, p.x), rx1 = std::max(rx1, p.x);
    rz0 = std::min(rz0, p.z), rz1 = std::max(rz1, p.z);
    ry0 = std::min(ry0, p.y), ry1 = std::max(ry1, p.y);
  }
  // The run-in and run-out count for the lowest point too: a stage that
  // starts steeply has its run-in below the start, and the water line
  // must be under that or the road would wade in.
  for (const RoadPoint& p : road.pts) ry0 = std::min(ry0, p.pos.y);
  const bool climb = c.isClimb();
  const float margin = 100;
  minX = rx0 - margin, maxX = rx1 + margin, minZ = rz0 - margin, maxZ = rz1 + margin;
  float area = (maxX - minX) * (maxZ - minZ);
  cell_ = std::max(3.0f, std::sqrt(area / 110000.0f));  // as terrainCell()
  nx_ = int((maxX - minX) / cell_) + 1;
  nz_ = int((maxZ - minZ) / cell_) + 1;
  maxX = minX + (nx_ - 1) * cell_;
  maxZ = minZ + (nz_ - 1) * cell_;

  // Nearest road point for every grid vertex, through a grid of bins.
  const float bin = 16;
  const int bx = int((maxX - minX) / bin) + 3, bz = int((maxZ - minZ) / bin) + 3;
  std::vector<std::vector<int>> bins(size_t(bx * bz));
  auto binOf = [&](float x, float z, int& ix, int& iz) {
    ix = std::clamp(int((x - minX) / bin) + 1, 0, bx - 1);
    iz = std::clamp(int((z - minZ) / bin) + 1, 0, bz - 1);
  };
  for (size_t i = 0; i < road.pts.size(); i += 2) {
    int ix, iz;
    binOf(road.pts[i].pos.x, road.pts[i].pos.z, ix, iz);
    bins[size_t(iz * bx + ix)].push_back(int(i));
  }
  // How many rings out from each bin the nearest bin with road in it is
  // (a chessboard distance transform, two passes): the search below starts
  // there, as every ring inside it is empty.
  std::vector<int> firstRing(size_t(bx * bz), 0);
  for (size_t i = 0; i < bins.size(); i++) firstRing[i] = bins[i].empty() ? bx + bz : 0;
  auto relax = [&](int ix, int iz, int jx, int jz) {
    if (jx < 0 || jz < 0 || jx >= bx || jz >= bz) return;
    int& r = firstRing[size_t(iz * bx + ix)];
    r = std::min(r, firstRing[size_t(jz * bx + jx)] + 1);
  };
  for (int iz = 0; iz < bz; iz++)
    for (int ix = 0; ix < bx; ix++)
      relax(ix, iz, ix - 1, iz), relax(ix, iz, ix - 1, iz - 1), relax(ix, iz, ix, iz - 1), relax(ix, iz, ix + 1, iz - 1);
  for (int iz = bz - 1; iz >= 0; iz--)
    for (int ix = bx - 1; ix >= 0; ix--)
      relax(ix, iz, ix + 1, iz), relax(ix, iz, ix + 1, iz + 1), relax(ix, iz, ix, iz + 1), relax(ix, iz, ix - 1, iz + 1);
  // The bins with road in it (for the search far from the road, below).
  std::vector<std::pair<int, int>> filled;
  for (int iz = 0; iz < bz; iz++)
    for (int ix = 0; ix < bx; ix++)
      if (!bins[size_t(iz * bx + ix)].empty()) filled.push_back({ix, iz});
  constexpr int kNearRings = 4;
  const size_t N = size_t(nx_) * size_t(nz_);
  std::vector<float> yr(N), lat(N);
  d_.assign(N, 0);
  s_.assign(N, 0);
  parallelRows(nz_, [&](int z) {
    int lastX = -1, lastZ = -1;  // the bin the last vertex's nearest point was in
    int bestRing = 0, bestDz = 0, bestDx = 0;
    for (int x = 0; x < nx_; x++) {
      float px = minX + x * cell_, pz = minZ + z * cell_;
      int cx, cz;
      binOf(px, pz, cx, cz);
      float best = FLT_MAX;
      int bi = 0;
      const int first = firstRing[size_t(cz * bx + cx)];
      if (first > kNearRings) {
        // Far from the road, its ring search spends its time on empty bins
        // (thousands for a corner of the map): check each bin with road in
        // it instead, unless it can't hold anything nearer. The same point
        // as the rings find: the nearest, ties to the first in their order
        // (ring, row, column, then the bin's own order), within 60 rings.
        bestRing = INT_MAX, bestDz = 0, bestDx = 0;
        auto consider = [&](int ix, int iz, int ring) {
          const int dz = iz - cz, dx = ix - cx;
          for (int i : bins[size_t(iz * bx + ix)]) {
            float ddx = road.pts[size_t(i)].pos.x - px, ddz = road.pts[size_t(i)].pos.z - pz;
            float dd = ddx * ddx + ddz * ddz;
            if (dd < best || (dd == best && std::tie(ring, dz, dx, i) < std::tie(bestRing, bestDz, bestDx, bi)))
              best = dd, bi = i, bestRing = ring, bestDz = dz, bestDx = dx;
          }
        };
        // (The last vertex's nearest first: the best start for skipping bins.)
        if (lastX >= 0 && std::max(std::abs(lastX - cx), std::abs(lastZ - cz)) < 60)
          consider(lastX, lastZ, std::max(std::abs(lastX - cx), std::abs(lastZ - cz)));
        for (const auto& [ix, iz] : filled) {
          const int ring = std::max(std::abs(ix - cx), std::abs(iz - cz));
          if (ring >= 60) continue;
          // (The bin's box: the binOf cells. Nothing in it is nearer than this.)
          const float x0 = minX + float(ix - 1) * bin, z0 = minZ + float(iz - 1) * bin;
          const float gx = std::max({0.0f, x0 - px, px - (x0 + bin)}), gz = std::max({0.0f, z0 - pz, pz - (z0 + bin)});
          if (gx * gx + gz * gz > best * 1.0001f + 1e-3f) continue;
          consider(ix, iz, ring);
        }
      }
      for (int ring = first; ring < 60 && first <= kNearRings; ring++) {
        // Only the ring's own bins (its edge), in the same order as a scan
        // of the whole square: the top and bottom rows in full, the two
        // ends of every row between.
        for (int dz = -ring; dz <= ring; dz++)
          for (int dx = -ring; dx <= ring; dx += (dz == -ring || dz == ring || ring == 0) ? 1 : 2 * ring) {
            int ix = cx + dx, iz = cz + dz;
            if (ix < 0 || iz < 0 || ix >= bx || iz >= bz) continue;
            for (int i : bins[size_t(iz * bx + ix)]) {
              float ddx = road.pts[size_t(i)].pos.x - px, ddz = road.pts[size_t(i)].pos.z - pz;
              float dd = ddx * ddx + ddz * ddz;
              if (dd < best) best = dd, bi = i;
            }
          }
        if (best < FLT_MAX && float(ring) * bin > std::sqrt(best) + bin) break;
      }
      if (best < FLT_MAX) binOf(road.pts[size_t(bi)].pos.x, road.pts[size_t(bi)].pos.z, lastX, lastZ);
      size_t k = size_t(z) * size_t(nx_) + size_t(x);
      d_[k] = std::sqrt(best);
      const RoadPoint& rp = road.pts[size_t(bi)];
      yr[k] = rp.pos.y;
      if (trail) {
        // Singletrack lies on the land with only centimetres to spare, so
        // its height here is read off the nearest metre of it exactly (the
        // bins only hold every other point).
        float near = FLT_MAX;
        for (int j = std::max(0, bi - 2); j < std::min(int(road.pts.size()) - 1, bi + 2); j++) {
          Vector3 a = road.pts[size_t(j)].pos, b = road.pts[size_t(j) + 1].pos;
          float abx = b.x - a.x, abz = b.z - a.z;
          float f = std::clamp(((px - a.x) * abx + (pz - a.z) * abz) / std::max(1e-6f, abx * abx + abz * abz), 0.0f, 1.0f);
          float dd = std::hypot(px - a.x - abx * f, pz - a.z - abz * f);
          if (dd < near) near = dd, yr[k] = a.y + (b.y - a.y) * f;
        }
      }
      s_[k] = float(bi) - road.lead;
      lat[k] = (px - rp.pos.x) * rp.right.x + (pz - rp.pos.z) * rp.right.z;  // + to the road's right
    }
  });

  // The land's broad shape: the road's height smeared out, so the slope
  // between two bits of road runs evenly from one to the other.
  std::vector<float> base = yr;
  boxBlur(base, nx_, nz_, std::max(2, int(18 / cell_)));

  // Peaks either side of a summit and behind it.
  std::vector<Peak> peaks;
  if (climb) {
    RoadPoint top = road.at(c.summitAt());
    Vector3 f = top.forward, r = top.right;
    for (int k = 0; k < 4; k++) {
      float side = k == 0 ? -1.0f : (k == 1 ? 1.0f : (k == 2 ? -0.4f : 0.5f));
      float ahead = k < 2 ? 30.0f : 170.0f + 40 * k;
      float off = k < 2 ? 170.0f + 30 * hash01(k, 1, seed) : 110.0f;
      Vector3 p = Vector3Add(top.pos, Vector3Add(Vector3Scale(r, side * off), Vector3Scale(f, ahead)));
      // Gentler country (woods, farmland, moor, coast) gets hills by its summits, not spires.
      float tall = std::clamp(B.mountains, 0.35f, 1.0f);
      peaks.push_back({p.x, p.z, top.pos.y + (110 + 80 * hash01(k, 2, seed)) * tall, 150 + 40 * hash01(k, 3, seed)});
    }
  }

  waterY = ry0 - 5.5f;
  // A real place's land (place.h), in the stage's frame: its origin the
  // trail at the stage's start, its heights from there.
  const RealPlace* real = c.place.get();
  const Vector2 realO = real ? real->trailAt(c.placeFrom) : Vector2{0, 0};
  const float realY0 = real ? real->trailHeight(c.placeFrom) : 0;
  const float realRough = real ? (real->invented ? 0.9f : std::clamp((real->dataCell - 2) / 48, 0.0f, 1.0f) * 1.6f) : 0;
  if (real) {
    // (No sea or lakes but the map's: the water line well under the lowest land.)
    float low = FLT_MAX;
    for (int z = 0; z < nz_; z += 4)
      for (int x = 0; x < nx_; x += 4) low = std::min(low, real->height(minX + x * cell_ + realO.x, minZ + z * cell_ + realO.y) - realY0);
    waterY = std::min(ry0, low) - 30;
    if (real->invented) waterY = real->sea - realY0;  // (the sea where the map's is)
  }
  form = plan ? *plan : planLandform(c, road, cell_);
  if (B.cliffs) buildCoast(coast, road, form, waterY, seed);
  // On a coast: where each vertex lies across it (see coastAt).
  if (coast.on) cz_.assign(N, -1);

  // What the road passes through (landform.h): each setting raises or
  // lowers the land beside its stretch of road. Worked out per vertex from
  // the nearest bit of road, then smoothed, since which bit is nearest (and
  // which side of it) jumps half way between two bits of road.
  std::vector<float> shift(N, 0), level(N, 0);
  parallelRows(nz_, [&](int z) {
    for (int x = 0; x < nx_; x++) {
      size_t k = size_t(z) * size_t(nx_) + size_t(x);
      const Stretch* st = form.at(s_[k]);
      if (!st || st->kind == Setting::Open || st->kind == Setting::Woods) continue;
      float w = form.weight(st->kind, s_[k]), d = d_[k];
      float fade = 1 - smoothstep(240, 440, d);
      float above = yr[k] - waterY;  // the road over the water line
      float side = std::clamp(lat[k] / 6, -1.0f, 1.0f) * float(st->side);  // +1 on the stretch's own side
      switch (st->kind) {
        case Setting::Balcony: {
          // Up the hillside on one side, from a cutting at the road's
          // edge; on the other down to the valley, a lake if the road is
          // low, or the sea.
          float up = 11 * smoothstep(halfW + 3, halfW + 10, d) +
                     72 * st->size * std::max(0.6f, B.mountains) * smoothstep(halfW + 8, 150, d);
          float drop = B.sea ? std::clamp(above + 10, 30.0f, 90.0f)
                             : std::min(60 * st->size, above + (B.lakes > 0 ? 4.0f : -2.0f));
          float down = std::max(0.0f, drop) * smoothstep(halfW + 3, 85, d);
          shift[k] = w * fade * (side > 0 ? side * up : side * down);
          break;
        }
        case Setting::Gorge: {
          // Walls on both sides, the stretch's own side the taller. The
          // other is a lower wall with the land rising behind it, kept
          // under a line 36 degrees down from the lower side (set for the
          // diorama camera, since dropped; kept as the gorge's shape).
          // (Sheer in the red-rock country. Elsewhere the walls lie back
          // enough for the woods to climb them, as a real valley's sides
          // do, rather than standing over the road as one bare face.)
          float tall = B.terraces ? 80 * st->size * smoothstep(halfW + 5, halfW + 34, d)
                                  : 62 * st->size * std::clamp((d - halfW - 6) / 58, 0.0f, 1.0f);  // an even slope of about 47 degrees
          float low = 15 * smoothstep(halfW + 5, halfW + 16, d) + 30 * st->size * smoothstep(45, 105, d);
          float a = (side + 1) / 2;
          shift[k] = w * fade * (low + (tall - low) * a);
          break;
        }
        case Setting::Ridge: {
          // The land falls away on both sides: to the water where it can.
          float drop = B.sea ? std::clamp(above + 8, 20.0f, 70.0f)
                             : std::min(42 * st->size, above + (B.lakes > 0 ? 3.0f : -2.0f));
          shift[k] = -w * std::max(0.0f, drop) * smoothstep(halfW + 5, 105, d) * fade;
          break;
        }
        case Setting::Village:
          // Level ground for the houses.
          level[k] = w * 0.85f * (1 - smoothstep(24, 75, d));
          break;
        default: break;
      }
    }
  });
  boxBlur(shift, nx_, nz_, std::max(1, int(5 / cell_)));
  boxBlur(level, nx_, nz_, std::max(1, int(6 / cell_)));

  // A named route's landmarks each stand on level ground of their own, and
  // its mounds (knolls, crags, buttes, hollows, lakes) are worked into the land.
  struct Spot {
    float x, z, r, y;
    Mound::Kind kind;
  };
  std::vector<Spot> pads, mounds;
  for (const Landmark& lm : c.plan.landmarks) {
    if (lm.over) continue;
    RoadPoint rp = road.at(lm.at);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, float(lm.side) * (halfW + lm.off)));
    pads.push_back({p.x, p.z, lm.pad, rp.pos.y + lm.raise, Mound::Knoll});
  }
  for (const Mound& m : c.plan.mounds) {
    RoadPoint rp = road.at(m.at);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, float(m.side) * (halfW + m.off)));
    mounds.push_back({p.x, p.z, std::max(m.radius, 2 * cell_), m.height, m.kind});
  }

  const float midX = (minX + maxX) / 2, midZ = (minZ + maxZ) / 2;
  if (B.volcano) {
    // The volcano stands where the road leaves it most room, as big as
    // fits; and there's always another across the water.
    size_t far = 0;
    for (size_t k = 0; k < N; k++)
      if (d_[k] > d_[far]) far = k;
    float room = d_[far] * 0.82f - 25;
    if (room >= 170) {
      volcano.x = minX + float(far % size_t(nx_)) * cell_, volcano.z = minZ + float(far / size_t(nx_)) * cell_;
      volcano.r = std::min(room, 520.0f), volcano.h = volcano.r * 0.52f;
      volcano.foot = base[far], volcano.seed = seed;
    }
    float a = hash01(3, 7, seed) * 6.2831853f, out = std::max(maxX - minX, maxZ - minZ) / 2 + 1500 + 900 * hash01(4, 7, seed);
    farVolcano.x = midX + out * std::cos(a), farVolcano.z = midZ + out * std::sin(a);
    farVolcano.r = 1250, farVolcano.h = 640, farVolcano.foot = waterY - 20, farVolcano.seed = seed + 1;
  }
  const float shelf = halfW + std::max(0.6f, 1.45f * cell_);
  h_.resize(N);
  // The land as it would lie without the road's shelf: kept for a trail,
  // whose shelf follows the hillside across (see crossFall).
  std::vector<float> natural(trail ? N : 0);
  // The broad lie of the land away from the road: its hills and the
  // mountains rising towards the block's edges (the small bumps, lakes,
  // peaks and the road's own works come after).
  auto hillsAt = [&](size_t k, float px, float pz) {
    float away = smoothstep(halfW + 4, 70, d_[k]);
    // Hills and hollows away from the road, bigger where the land is high.
    float relief = (22 + 0.25f * (yr[k] - ry0)) * B.relief * form.relief;
    float h = fbm(px * 0.0045f, pz * 0.0045f, seed, 4) * relief * away;
    // The road runs in a valley: mountains rise towards the block's edges.
    float ex = std::fabs(px - (minX + maxX) / 2) / ((maxX - minX) / 2);
    float ez = std::fabs(pz - (minZ + maxZ) / 2) / ((maxZ - minZ) / 2);
    float edge = smoothstep(0.45f, 1.0f, std::max(ex, ez)) * smoothstep(60, 220, d_[k]);
    // (Only the lower slopes in the block, rising at a slope a valley's
    // sides have: the mountains go on up beyond it, in the skirt. All
    // their height inside the block's last hundred metres or so made a
    // sheer wall across the view.)
    h += edge * edge * (B.terraces ? 1.0f : 0.45f) * (110 + 130 * crests(px * 0.006f, pz * 0.006f, seed + 17, 4)) * B.mountains *
         form.mountains(px - midX, pz - midZ);
    return h;
  };
  // Worn by the weather: gullies down the hillsides, spurs between them
  // (erosion.h). Not on the road or close by it (its cuttings and banks
  // are its own), not in sand (the wind shapes dunes) nor the red-rock
  // country's stepped mesas, nor a real place (its survey has its own).
  std::vector<float> worn;
  crease_.assign(N, 0.0f);
  if (gErosion && !real && !B.dunes && !B.terraces) {
    std::vector<float> lie(N);
    parallelRows(nz_, [&](int z) {
      for (int x = 0; x < nx_; x++) {
        size_t k = size_t(z) * size_t(nx_) + size_t(x);
        lie[k] = base[k] + hillsAt(k, minX + x * cell_, minZ + z * cell_);
      }
    });
    worn.assign(N, 0.0f);
    ErosionParams ep = wornFor(B);
    ep.sample = cell_;
    const int span = std::max(1, int(std::lround(30 / cell_)));
    parallelRows(nz_, [&](int z) {
      for (int x = 0; x < nx_; x++) {
        size_t k = size_t(z) * size_t(nx_) + size_t(x);
        float fade = smoothstep(halfW + 12, 110, d_[k]);
        if (fade <= 0) continue;
        // (The slope over some 60 m: by the knobs on it, a cell or two
        // across, the gullies wandered every way and the hillsides came out
        // like crumpled foil.)
        int x0 = std::max(x - span, 0), x1 = std::min(x + span, nx_ - 1), z0 = std::max(z - span, 0), z1 = std::min(z + span, nz_ - 1);
        Vector2 g{(lie[size_t(z) * size_t(nx_) + size_t(x1)] - lie[size_t(z) * size_t(nx_) + size_t(x0)]) / (float(x1 - x0) * cell_),
                  (lie[size_t(z1) * size_t(nx_) + size_t(x)] - lie[size_t(z0) * size_t(nx_) + size_t(x)]) / (float(z1 - z0) * cell_)};
        Eroded e = erode(minX + x * cell_, minZ + z * cell_, g, seed + 101, ep);
        worn[k] = e.dh * fade;
        crease_[k] = e.crease * fade;
      }
    });
    // Rounded off over a few metres: a gully's floor and a spur's crest
    // came to a sharp crease along a single row of the grid, where field
    // rows and tumbled wall stones couldn't lie flat.
    const int r = std::max(1, int(std::lround(8 / cell_)));
    for (int pass = 0; pass < 2; pass++) {
      std::vector<float> src = worn;
      parallelRows(nz_, [&](int z) {
        for (int x = 0; x < nx_; x++) {
          float sum = 0;
          int n = 0;
          for (int o = -r; o <= r; o++) {
            int xx = pass == 0 ? x + o : x, zz = pass == 0 ? z : z + o;
            if (xx < 0 || xx >= nx_ || zz < 0 || zz >= nz_) continue;
            sum += src[size_t(zz) * size_t(nx_) + size_t(xx)], n++;
          }
          worn[size_t(z) * size_t(nx_) + size_t(x)] = sum / float(n);
        }
      });
    }
  }
  parallelRows(nz_, [&](int z) {
    for (int x = 0; x < nx_; x++) {
      size_t k = size_t(z) * size_t(nx_) + size_t(x);
      float px = minX + x * cell_, pz = minZ + z * cell_;
      float h = base[k];
      float away = smoothstep(halfW + 4, 70, d_[k]);
      if (real) {
        // A real place: the land as surveyed. Where the survey is coarse
        // (Terrain 50's 50 m posts) the small hummocks it can't see are
        // made up, a metre or two, away from the trail.
        h = real->height(px + realO.x, pz + realO.y) - realY0;
        h += fbm(px * 0.02f, pz * 0.02f, seed + 3, 3) * realRough * away * (1 - smoothstep(0, 0.3f, real->lakeAt(px + realO.x, pz + realO.y)));
        for (const Spot& pd : pads) {
          float dd = std::hypot(px - pd.x, pz - pd.z);
          if (dd < pd.r + 26) h += (pd.y - 0.1f - h) * (1 - smoothstep(pd.r, pd.r + 26, dd));
        }
      } else {
      h += hillsAt(k, px, pz);
      if (!worn.empty()) h += worn[k];
      float ex = std::fabs(px - (minX + maxX) / 2) / ((maxX - minX) / 2);
      float ez = std::fabs(pz - (minZ + maxZ) / 2) / ((maxZ - minZ) / 2);
      h += fbm(px * 0.02f, pz * 0.02f, seed + 3, 3) * (0.8f + 3.5f * away);
      if (B.dunes) {
        // (Along a ridge the trail is on the crest: the dunes round about
        // fall away with the land rather than standing over it; in a
        // gorge, the walls are the gorge's.)
        const Stretch* st = form.at(s_[k]);
        float calm = st && (st->kind == Setting::Ridge || st->kind == Setting::Gorge) ? 1 - 0.85f * form.weight(st->kind, s_[k]) * (1 - smoothstep(240, 440, d_[k])) : 1.0f;
        h += duneHeight(px, pz, seed) * smoothstep(halfW + 8, halfW + 48, d_[k]) * calm;
      }
      // Some hollows sink below the water line and make lakes.
      float hollow = B.lakes <= 0 || B.cliffs ? 0.0f
                                  : smoothstep(0.15f + 0.3f * (1 - B.lakes), 0.55f + 0.3f * (1 - B.lakes),
                                               fbm(px * 0.004f, pz * 0.004f, seed + 13, 2));
      hollow = std::min(hollow, 1.0f);
      hollow *= 1 - smoothstep(0, 15, shift[k]);  // no lake up a balcony's hillside or in a gorge's wall
      // Down to the water where the land is near it; high above it (up a
      // climb, where the water level is the valley's far below) only a
      // gentle dip: sinking it all the way dug sheer-walled pits a hundred
      // metres and more deep round a col's summit.
      {
        const float above = h - waterY + 4, dip = std::min(above, 14.0f);
        h -= hollow * away * 0.9f * (above + (dip - above) * smoothstep(20, 45, above));
      }
      float crest = ridged(px * 0.008f, pz * 0.008f, seed + 7);
      float mtn = h;
      for (const Peak& pk : peaks) {
        float dd = std::sqrt((px - pk.x) * (px - pk.x) + (pz - pk.z) * (pz - pk.z));
        float v = std::max(0.0f, 1 - dd / pk.r);
        if (v <= 0) continue;
        float shape = std::min(1.0f, std::pow(v, 1.5f) * (3 - 2 * v));
        mtn = std::max(mtn, h + (pk.tip * (0.85f + 0.3f * crest) - h) * shape);
      }
      mtn += ridged(px * 0.03f, pz * 0.03f, seed + 9, 3) * std::min(mtn - h, 40.0f) * 0.35f;
      // (Rising from well back off the road: closer in, they stood over it
      // as one sheer face filling the sky, steeper than any valley side.)
      h += (mtn - h) * smoothstep(30, 170, d_[k]);
      // (A setting's drop stops at the water: a lake at most, and in the desert not that.)
      if (shift[k] < 0 && !B.sea) h = std::max(h + shift[k], std::min(h, waterY + (B.lakes > 0 ? -4.0f : 2.5f)));
      else h += shift[k];
      h += (yr[k] - 0.1f - h) * level[k];
      for (const Spot& pd : pads) {
        float dd = std::hypot(px - pd.x, pz - pd.z);
        if (dd < pd.r + 26) h += (pd.y - 0.1f - h) * (1 - smoothstep(pd.r, pd.r + 26, dd));
      }
      for (const Spot& m : mounds) {
        float v = 1 - std::hypot(px - m.x, pz - m.z) / m.r;
        if (v <= 0) continue;
        float keep = smoothstep(halfW + 6, halfW + 26, d_[k]);  // not on the road
        float soft = v * v * (3 - 2 * v);
        switch (m.kind) {
          case Mound::Knoll: h += m.y * soft * keep; break;
          case Mound::Crag:  // steep-sided and rough, so it shows as rock
            h += m.y * smoothstep(0.0f, 0.4f, v) * (0.72f + 0.28f * v) * (1 + 0.3f * fbm(px * 0.035f, pz * 0.035f, seed + 91, 3)) * keep;
            break;
          case Mound::Butte: h += m.y * smoothstep(0.0f, 0.24f, v) * (1 + 0.04f * fbm(px * 0.05f, pz * 0.05f, seed + 92, 2)) * keep; break;
          case Mound::Hollow: h -= m.y * soft * keep; break;
          case Mound::Lake:  // down under the water line, whatever the land was doing
            h += std::min(0.0f, waterY - 3.5f - h) * smoothstep(0.0f, 0.5f, v) * keep;
            break;
        }
      }
      if (B.sea && !B.cliffs) {
        // An island: the land slopes down to beaches and the sea at the edges.
        float coast = smoothstep(0.45f, 0.92f, std::max(ex, ez) + 0.12f * fbm(px * 0.01f, pz * 0.01f, seed + 23, 2));
        coast *= smoothstep(halfW + 30, halfW + 130, d_[k]);
        h += (waterY - 12 - h) * coast;
      }
      // The volcano: the land rises to it from wherever it was (the sea too).
      if (float cone = volcano.height(px, pz)) h = std::max(h, std::max(h, volcano.foot - 15) + cone);
      if (coast.on) {
        // The coast (Coastline): seaward of the trail the land is held
        // under a ceiling. From the trail it falls at 35 degrees (the
        // hogsback: by the trail's own height, so it never undercuts it)
        // to a bench at the cliff top, then the cliff drops to the sea,
        // or in a cove to a beach that runs out gently under the water.
        float at, q;
        coast.locate(px, pz, &at, &q);
        const float tr = coast.value(coast.trail, at);
        if (q <= tr - 4) {
          // Inland: fields, never down at the sea's level in a hollow (a
          // pond of sea water in a field, a beach in the middle of it).
          h = std::max(h, waterY + 4 + 0.02f * std::max(0.0f, tr - q));
        } else {
          const float edge = coast.value(coast.edge, at), top = waterY + coast.value(coast.top, at);
          const float sand = coast.value(coast.beach, at);
          const float fall = coast.value(coast.fall, at);
          // (A fishing village's street keeps its level ground either side first.)
          const float level = 2 + 22 * coast.value(coast.harbour, at);
          const float hog = yr[k] + 0.3f - std::max(0.0f, d_[k] - halfW - level) * fall;
          // The cliff top isn't a table's edge: the land rolls over a
          // shoulder to it, rising inland at about 25 degrees.
          const float shoulder = top + std::min(0.45f, 0.8f * fall) * std::max(0.0f, edge - q);
          // The cliff's foot: a beach's top in a cove, otherwise under the water.
          const float foot = waterY - 4 + 5.6f * sand;
          // Buttresses and gullies: the face lies back more in some places than others.
          const float sAt = at * coast.step;
          const float lean = 0.55f + 0.5f * (0.5f + 0.5f * fbm(sAt / 35.0f, 11.5f, seed + 221, 2));
          const float face = 2 + lean * 0.42f * std::max(0.0f, top - foot);
          float ceil;
          if (q < edge) {
            ceil = std::max(hog, shoulder);
            // (and no hollow below the shoulder: it is the cliff top, not a pond by the sea)
            if (q > tr + 3) h = std::max(h, std::min(ceil, top - 1.5f + 1.2f * fbm(px * 0.05f, pz * 0.05f, seed + 211, 2)));
          } else if (q < edge + face) {
            // Over the brink (rounded), then the face: steepest in its
            // upper part, easing at the foot into a slope of fallen rock.
            float f = (q - edge) / face;
            float fall = f < 0.12f ? 0.5f * f * f / 0.12f : 0.06f + (f - 0.12f) * (1.25f - 0.5f * (f - 0.12f) / 0.88f) / 1.15f;
            ceil = top + (foot - top) * std::min(1.0f, fall);
          } else {
            // A wave-cut platform of rock at the foot, awash, then the sea bed.
            float o = q - edge - face;
            float shelf = 8 + 22 * (0.5f + 0.5f * fbm(sAt / 80.0f, 13.5f, seed + 223, 2));
            float bed = o < shelf ? waterY - 0.7f - 0.05f * o : std::max(waterY - 0.7f - 0.05f * shelf - (o - shelf) * 0.25f, waterY - 30);
            float beach = waterY + 1.6f - o * 0.06f;
            ceil = bed + (std::max(bed, beach) - bed) * sand;
          }
          // Stacks standing off the point.
          for (size_t si = 0; si < coast.stacks.size(); si++) {
            const Vector3& sp = coast.stacks[si];
            float dd = std::hypot(px - sp.x, pz - sp.z), r = coast.stackR[si];
            if (dd < r * 1.8f) ceil = std::max(ceil, waterY - 1 + (sp.y - waterY + 1) * smoothstep(r * 1.8f, r * 0.9f, dd));
          }
          // Rough rock, not a smooth wall: the face and its foot broken up.
          if (q > edge - 2) ceil += (1.6f + 0.04f * (top - waterY)) * fbm(px * 0.09f, pz * 0.09f, seed + 213, 3) * (1 - sand);
          h = std::min(h, ceil);
          cz_[k] = q < edge ? std::clamp((q - tr) / std::max(1.0f, edge - tr), 0.0f, 1.0f) : 2 + sand;
        }
      }
      if (B.terraces) {
        // Red rock: the land steps down in ledges with sheer faces between.
        const float step = 7.5f;
        // (Ledges start above the water line: a dry canyon floor, no lakes.)
        float f = (h - waterY - 1.5f) / step, fl = std::max(0.0f, std::floor(f));
        float stepped = waterY + 1.5f + (fl + smoothstep(0.72f, 1.0f, f - fl)) * step;
        h += (stepped - h) * smoothstep(halfW + 8, halfW + 40, d_[k]);
      }
      }  // (the generated land)
      // Cut and fill: the ground meets the road edge and blends out.
      // Level out to `shelf`: far enough that no triangle with a corner on
      // the road has another up a bank, so the land never laps over the tarmac.
      float flat = yr[k] - 0.12f;
      // (Only where the land would stand above the road, a bank that could
      // lap over it. Where it falls away below, it falls from just past the
      // verge, rounding over: on a coarse grid (a big block, as a climb's
      // with its hairpins) the full shelf was a flat terrace ten metres wide
      // past the verge with a hard lip, beside a col's road.)
      const float fill = halfW + 2.5f, reachDown = std::max(10.4f, 2.5f * cell_);
      float t = h >= flat ? smoothstep(shelf, shelf + 10.4f, d_[k]) : smoothstep(fill, fill + reachDown, d_[k]);
      h_[k] = flat + (h - flat) * t;
      if (trail) natural[k] = h;
    }
  });
  if (trail) {
    // Singletrack isn't a road on a built-up bench: across a hillside the
    // ground keeps some of its fall right through the trail, and the trail
    // (scenery.cpp trailSurface) leans with it. The fall at each metre of
    // trail is the land's, measured a stride beyond the shelf either side,
    // up to kTrailMaxFall; level by bridges and round switchbacks (their
    // berms), and smoothed along the way.
    auto sampleNatural = [&](float x, float z) {
      float fx = std::clamp((x - minX) / cell_, 0.0f, float(nx_ - 1) - 0.001f);
      float fz = std::clamp((z - minZ) / cell_, 0.0f, float(nz_ - 1) - 0.001f);
      int ix = int(fx), iz = int(fz);
      float tx = fx - ix, tz = fz - iz;
      auto at = [&](int a, int b) { return natural[size_t(b) * size_t(nx_) + size_t(a)]; };
      float a = at(ix, iz) + (at(ix + 1, iz) - at(ix, iz)) * tx;
      float b = at(ix, iz + 1) + (at(ix + 1, iz + 1) - at(ix, iz + 1)) * tx;
      return a + (b - a) * tz;
    };
    const float reach = shelf + 6;
    std::vector<float> fall(road.pts.size(), 0);
    for (size_t i = 0; i < road.pts.size(); i++) {
      const RoadPoint& rp = road.pts[i];
      Vector3 l = Vector3Subtract(rp.pos, Vector3Scale(rp.right, reach)), r = Vector3Add(rp.pos, Vector3Scale(rp.right, reach));
      if (!inside(l.x, l.z, cell_) || !inside(r.x, r.z, cell_)) continue;
      float g = (sampleNatural(r.x, r.z) - sampleNatural(l.x, l.z)) / (2 * reach);
      float s = float(i) - road.lead;
      if (form.bridgeAt(s, 12)) g = 0;
      fall[i] = std::clamp(g, -kTrailMaxFall, kTrailMaxFall) * (1 - std::min(1.0f, rp.hairpin * 2));
    }
    fall_.assign(fall.size(), 0);
    const int span = 8;
    for (size_t i = 0; i < fall.size(); i++) {
      float sum = 0;
      int n = 0;
      for (int j = std::max(0, int(i) - span); j <= std::min(int(fall.size()) - 1, int(i) + span); j++) sum += fall[size_t(j)], n++;
      fall_[i] = sum / float(n);
    }
    lead_ = road.lead;
    parallelRows(nz_, [&](int z) {
      for (int x = 0; x < nx_; x++) {
        size_t k = size_t(z) * size_t(nx_) + size_t(x);
        float t = smoothstep(shelf, shelf + 10.4f, d_[k]);
        // (Under a surveyed place's bridge, the river's own bed and banks.)
        if (real && !real->invented)
          if (const Bridge* b = form.bridgeAt(s_[k], 0)) t = std::max(t, smoothstep(0.5f, 3.0f, std::min(s_[k] - b->from, b->to - s_[k])));
        // (Just under the trail's edges, which sit on it: see trailSurface.)
        float flat = yr[k] - kTrailSink + crossFall(s_[k]) * lat[k];
        h_[k] = flat + (natural[k] - flat) * t;
      }
    });
  }
  // A bridge is only built over water: where no stream could run under it
  // (it sits on a rise, the land falling away down its gully both ways),
  // the road crosses on the ground instead, with no gully. (Not where no
  // stream runs anyway: the desert's dry washes; nor a named route's own
  // streams, part of its story.)
  if (B.lakes > 0 && !B.dunes && !real) {
    std::vector<GullyPt> line;
    std::vector<Bridge> keep;
    for (size_t bi = 0; bi < form.bridges.size(); bi++) {
      size_t mid = 0, from = 0;
      bool down = true;
      if (form.bridges[bi].planned || (gullyLine(bi, seed, true, &line, &mid) && gullyCourse(line, mid, waterY, &down, &from)))
        keep.push_back(form.bridges[bi]);
    }
    form.bridges.swap(keep);
  }
  // Streams: each cuts its gully down through the land, and through the
  // road's own bed, which is where the bridge goes.
  g_.assign(N, 0);
  for (const Bridge& b : form.bridges)
    parallelRows(nz_, [&](int z) {
      for (int x = 0; x < nx_; x++) {
        float cut = b.cut(minX + x * cell_, minZ + z * cell_);
        if (cut <= 0) continue;
        size_t k = size_t(z) * size_t(nx_) + size_t(x);
        h_[k] -= cut;
        g_[k] = std::max(g_[k], cut / b.depth);
      }
    });

  // Rivers: each its channel, a metre and a half deep in the middle, and
  // its banks running up from the water to the land.
  r_.assign(N, 0);
  if (!form.rivers.empty()) rl_.assign(N, 0);
  rw_.assign(N, -FLT_MAX);
  constexpr float kRiverFar = 90;  // how far beyond a new river its valley's far side goes
  for (const River& rv : form.rivers) {
    const float banks = rv.half + rv.bank, reach = rv.back.empty() ? banks : std::max({banks, kRiverFar, *std::max_element(rv.back.begin(), rv.back.end())});
    float x0 = FLT_MAX, x1 = -FLT_MAX, z0 = FLT_MAX, z1 = -FLT_MAX;
    for (const Vector3& p : rv.path) x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), z0 = std::min(z0, p.z), z1 = std::max(z1, p.z);
    parallelRows(nz_, [&](int z) {
      const float pz = minZ + z * cell_;
      if (pz < z0 - reach || pz > z1 + reach) return;
      for (int x = 0; x < nx_; x++) {
        const float px = minX + x * cell_;
        if (px < x0 - reach || px > x1 + reach) continue;
        float across, wy, at = 0;
        Vector3 flow{};
        if (!rv.nearest(px, pz, reach, &across, &wy, &flow, &at)) continue;
        size_t k = size_t(z) * size_t(nx_) + size_t(x);
        const float a = across / rv.half;
        const Vector3 q = rv.path[size_t(at)];
        const bool trails = !rv.back.empty() && (flow.x * (pz - q.z) - flow.z * (px - q.x)) * rv.trailSide > 0;
        // A river lies in the bottom of its own valley. Beside a trail on a
        // falling slope the land beyond it went on down, and its water stood
        // on a ledge: so there the land comes up from the far bank to a low
        // rise, and falls away behind that. (Not across the trail where it
        // comes round again, a stream's gully or a lake, nor past the ends.)
        if (!rv.rapid.empty() && !trails && a > 1) {
          const float crest = rv.half + rv.bank + 10, past = std::max(0.0f, across - crest);
          const float rise = 3.4f + 1.1f * std::sin(at * 0.11f) + 0.7f * std::sin(at * 0.27f + 2);
          const float land = wy + 0.4f + rise * smoothstep(rv.half, crest, across) - 0.4f * (past - 8 * (1 - std::exp(-past / 8)));
          const float w = smoothstep(halfW + 10, halfW + 30, d_[k]) * (1 - std::min(1.0f, g_[k])) * smoothstep(waterY, waterY + 3, h_[k]) *
                          (1 - smoothstep(reach - 25, reach, across)) * smoothstep(0, 8, std::min(at, float(rv.path.size() - 1) - at));
          if (land > h_[k]) h_[k] += (land - h_[k]) * w;
        }
        const float open = trails ? rv.along(rv.open, at) : 0.0f, back = open > 0 ? rv.along(rv.back, at) : banks;
        if (across >= (open > 0 ? back : banks)) continue;
        // Bed: deepest in the middle; then up out of the water and the bank
        // steepening away from it, until it meets the land.
        float floor = a < 1 ? wy - 1.5f + 1.2f * a * a : wy - 0.3f + 18 * std::pow((across - rv.half) / rv.bank, 1.6f);
        float hold = 0.3f;
        if (!rv.rapid.empty()) {
          // (The new ones: a strath a little over the water, for buildRivers'
          // channel to be cut in; then a steep bank, or on the trail's side,
          // where it lies open, a slope up to the trail's own level.)
          const float past = std::max(0.0f, across - rv.half - 0.6f), up = std::min(1.0f, past / (back - rv.half - 0.6f));
          const float steep = 18 * std::pow(past / rv.bank, 1.6f);
          const float lip = std::max(0.0f, up - 0.9f) * 10;
          const float slope = std::max(0.3f, rv.along(rv.rise, at) - kRiverCut - 0.2f) * up + 4 * lip * lip;
          floor = wy + kRiverCut + steep + (slope - steep) * open;
          hold = 0.3f - 0.2f * open;
        }
        h_[k] = std::min(h_[k], floor);
        // Where the land beyond is lower than the water (the far side of a
        // river on a falling slope), a low bank holds it in, so its water
        // never stands out over the ground.
        if (a >= 1 && across < rv.half + 0.6f * rv.bank) h_[k] = std::max(h_[k], wy + 0.4f + hold * (across - rv.half));
        r_[k] = std::max(r_[k], 1 - smoothstep(rv.half * 0.8f, rv.rapid.empty() ? banks : rv.half + 3.5f, across));
        rl_[k] = std::max(rl_[k], 1 - smoothstep(rv.half * 0.8f, open > 0 ? back : banks, across));
        rw_[k] = std::max(rw_[k], wy);
      }
    });
  }

  if (real && real->invented)  // (and its lakes' shores: the same wet band along them)
    for (int z = 0; z < nz_; z++)
      for (int x = 0; x < nx_; x++)
        if (real->lakeAt(minX + x * cell_ + realO.x, minZ + z * cell_ + realO.y) > 0) {
          float& wy = rw_[size_t(z) * size_t(nx_) + size_t(x)];
          wy = std::max(wy, real->lakeY - realY0);
        }

  peakY = -FLT_MAX;
  float lowY = FLT_MAX;
  for (float v : h_) peakY = std::max(peakY, v), lowY = std::min(lowY, v);
  baseY = std::min(lowY, waterY) - 26;
  snowLine = (climb ? ry1 + 45 : ry1 + 110) + B.snowLine;
  treeLine = (climb ? ry1 + 12 : ry1 + 70) + B.treeLine;
  // (An invented place's map says where its woods stop; snow lies on the high tops beyond it.)
  if (real && real->invented) treeLine = 420 - realY0, snowLine = 780 - realY0;
  const float rockLine = climb ? ry1 + 10 : ry1 + 60;

  // Low-poly mesh: grid vertices nudged sideways so triangles are
  // irregular, each triangle its own colour.
  auto vert = [&](int x, int z) {
    size_t k = size_t(z) * size_t(nx_) + size_t(x);
    float jx = 0, jz = 0;
    bool edge = x == 0 || z == 0 || x == nx_ - 1 || z == nz_ - 1;
    if (!edge && d_[k] > halfW + std::max(3.0f, 1.45f * cell_)) {  // (not the level shelf by the road)
      jx = (hash01(x, z, seed + 11) - 0.5f) * cell_ * 0.55f;
      jz = (hash01(x, z, seed + 12) - 0.5f) * cell_ * 0.55f;
    }
    return Vector3{minX + x * cell_ + jx, h_[k], minZ + z * cell_ + jz};
  };

  const Color grassA = B.grassA, grassB = B.grassB, grassDark = B.grassDark, meadow = B.meadow, rockA = B.rockA,
              rockB = B.rockB, snow = B.snow, gravel = B.verge, dirt = hex(0x8c6c4a), sand = B.sand, turf = B.turf;
  // Woods, farmland, moor and coast keep their green on all but the
  // steepest ground, where the alpine biomes turn to rock.
  const bool gentle = B.mountains < 0.7f && !B.snowy;
  // Tuscan fields, heather and leaf litter.
  const Color fieldCols[6] = {hex(0xd9be6a), hex(0x9fbf5c), hex(0xa47c55), hex(0xe3c13a), hex(0x857d92), hex(0xcdb98a)};
  const Color lavenderEarth = hex(0xcdb991);  // pale and stony, under the rows of lavender
  const Color heather = hex(0x7e5f78), peat = hex(0x7a6248), leaves = hex(0xc0703a);
  // A triangle's colour from its centre, its (upward) normal and how far
  // it is from the road; `fine` and `patch` are its small and large noise.
  // `coarse` (0..1) is for the big triangles far out, which leave out the
  // small patterns (single fields, heather) that would only look like confetti.
  // colourOf also says which photo material the triangle is (material.h).
  const uint8_t groundMat = mat(groundMaterial(B.id));
  // (colourOf's second answer: one per thread, as the colours are worked out on every core.)
  static thread_local uint8_t matOf;
  matOf = 0;
  auto colourOf = [&](Vector3 m, Vector3 n, float dist, float fine, float patch, float coarse = 0) {
    Color col;
    // In the block, what's steep is judged by the lie of the land over a
    // few metres, not by each nudged triangle's own facing: by that, rock
    // and grass (or snow) flicked from one triangle to the next, a confetti
    // of both over every slope, where real ground has patches and bands.
    if (coarse <= 0 && m.x > minX + cell_ && m.x < maxX - cell_ && m.z > minZ + cell_ && m.z < maxZ - cell_) {
      const float e = 1.5f * cell_;
      float dx = (sample(h_, m.x + e, m.z) - sample(h_, m.x - e, m.z)) / (2 * e);
      float dz = (sample(h_, m.x, m.z + e) - sample(h_, m.x, m.z - e)) / (2 * e);
      Vector3 lie = Vector3Normalize({-dx, 1, -dz});
      n = Vector3Normalize(Vector3Lerp(n, lie, 0.75f));
    }
    matOf = groundMat;
    float gully = coarse > 0 ? 0.0f : gullyAt(m.x, m.z);
    const float wet = coarse > 0 ? 0.0f : riverAt(m.x, m.z);
    if (wet > 0.8f) {
      col = mix(mix(sand, rockB, 0.5f), rockA, fine * 0.35f);  // a river's stony bed
      matOf = mat(Material::Ground);
    } else if (wet > 0.3f && n.y > 0.45f) {
      // Its banks: a strip of green by the water, whatever the land round
      // about (in the canyon, sedge and willow scrub in the sand), patchy,
      // fading into the land's own colour on the way up, a muddy margin
      // at the water's edge.
      Color green = mix(mix(hex(0x5f7536), hex(0x4b5f2c), fine), grassDark, 0.2f * patch);
      Color land = B.terraces || B.oasis > 0 ? mix(sand, rockB, 0.25f * fine) : mix(grassA, grassB, fine);
      float lush = smoothstep(0.3f, 0.6f, wet) * (0.75f + 0.25f * patch);
      col = mix(land, green, lush);
      col = mix(col, hex(0x6d6448), smoothstep(0.68f, 0.8f, wet));
      matOf = lush > 0.5f ? mat(Material::Grass) : groundMat;
    } else if (gully > 0.72f && n.y < 0.7f && !B.dunes) {
      // Where the stream comes down a crag: a dark cleft of wet rock, not
      // a pale stripe of gravel (or of snow) drawn down the face.
      col = shade(mix(rockA, rockB, fine), 0.72f);
      matOf = mat(Material::Rock);
    } else if (gully > 0.72f) {
      col = mix(mix(sand, rockB, B.lakes > 0 && !B.dunes ? 0.45f : 0.1f), rockA, fine * 0.3f);  // a stream's stony bed (or a dry wash)
      matOf = mat(Material::Ground);
    } else if (gully > 0.08f && n.y < 0.9f) {
      // Its banks: green with moss and grass where they lie back, bare
      // where they are steep (no green smear down a cliff).
      const float moss = B.terraces ? 0.0f : (0.35f * patch + 0.3f) * smoothstep(0.55f, 0.8f, n.y);
      col = mix(mix(rockA, rockB, fine), grassDark, moss);
      matOf = mat(Material::Rock);
    } else if (!trail && dist < halfW + 0.3f - 0.4f * cell_ && n.y > 0.72f) {  // under the road (a cutting's face is rock; the road's
      // edge triangles, which on a coarse grid reach metres past it, are the land's)
      // (The road's own strip is the verge now: see roadSurface. Singletrack
      // has none: the grass comes right up to the worn line.)
      col = mix(gravel, dirt, fine * 0.3f);
      matOf = mat(Material::Dirt);
    } else if (coast.on && coarse <= 0 && m.y >= waterY + 3 && coastAt(m.x, m.z) >= 2 && n.y < 0.82f) {
      // A sea cliff's face: dark slate and granite in rough bands, thrift
      // and grass only on the ledges that lie back.
      col = mix(mix(rockA, rockB, fine), B.strata[(int(std::floor(m.y / 3.0f + 2 * patch)) % 4 + 4) % 4], 0.35f);
      col = mix(col, grassDark, smoothstep(0.6f, 0.8f, n.y) * (0.5f + 0.3f * patch));
      matOf = mat(Material::Rock);
    } else if (coast.on && coarse <= 0 && m.y < waterY + 3 && coastAt(m.x, m.z) >= 2 && coastAt(m.x, m.z) < 2.45f) {
      // The foot of a sea cliff: bare rock, dark and wet, a wave-cut
      // platform out under the water (sand only in the coves).
      col = shade(mix(rockA, rockB, fine), 0.78f + 0.12f * patch);
      matOf = mat(Material::Rock);
    } else if (B.fjord && dist > halfW + 2 && m.y < waterY + 3.2f && m.y > waterY - 6) {
      // A fjord's shore: no beach, but rock and shingle down into deep
      // water, dark and wet at the waterline.
      col = shade(mix(mix(rockA, rockB, fine), sand, 0.25f + 0.2f * patch), 0.85f + 0.1f * smoothstep(waterY, waterY + 3, m.y));
      matOf = mat(Material::Rock);
    } else if (B.fjord && coarse < 0.6f && dist > halfW + 3 && n.y < 0.95f && n.y > 0.5f &&
               fbm(m.x * 0.045f, m.z * 0.045f, seed + 71, 2) > 0.2f - 0.35f * (0.95f - n.y)) {
      // Glacier-scoured granite through thin soil: grey slabs and
      // whalebacks on the slopes, more of them the steeper it is, moss at
      // their edges (scenery.cpp keeps the trees off them).
      col = mix(mix(rockA, rockB, fine), grassDark, 0.1f + 0.15f * std::max(0.0f, patch));
      matOf = mat(Material::Rock);
    } else if (m.y < waterY + (B.sea ? 2.6f : 0.8f)) {
      col = mix(sand, shade(sand, 0.92f), fine);  // shore, beach and lake bed
      matOf = mat(Material::Sand);
    } else if (B.terraces && n.y < 0.75f) {
      // Cliff faces banded in the sandstone's layers.
      col = mix(B.strata[(int(std::floor(m.y / 2.5f)) % 4 + 4) % 4], rockB, 0.25f + 0.2f * fine);
      matOf = mat(Material::Rock);
    } else if (B.terraces && n.y < 0.86f + 0.06f * patch) {
      // Below the cliffs the slopes are slickrock and ledges, the sandstone
      // showing through, not sand: sand only lies where the land is flat.
      col = mix(mix(sand, B.strata[(int(std::floor(m.y / 4.0f)) % 4 + 4) % 4], 0.45f), rockB, 0.15f + 0.2f * fine);
      matOf = mat(Material::Rock);
    } else if (B.dunes && n.y < 0.72f && m.y >= waterY + 0.8f) {
      // A steep dune face is bare sand, not rock: nothing holds on it.
      col = mix(mix(sand, hex(0xd2c8b2), 0.4f * fine), hex(0xbfb49c), 0.25f + 0.2f * patch);
      matOf = mat(Material::Sand);
    } else if (gentle ? n.y < 0.42f + 0.08f * patch
                      : (n.y < 0.62f && m.y > ry0 + (ry1 - ry0) * 0.55f && climb) || n.y < 0.5f ||
                            (m.y > rockLine && n.y < 0.8f && patch > -0.1f && !B.terraces && !B.fells) ||
                            (coarse > 0 && m.y > rockLine + 60 && n.y < 0.93f && !B.terraces && !B.fells)) {
      // (A fell is snow from foot to top: rock only where it's steep. Its
      // broad slopes as patches of bare rock read as painted squares.)
      col = mix(rockA, rockB, fine);
      matOf = mat(Material::Rock);
    } else if (m.y > snowLine + patch * 25 + 120 * coarse) {  // far off, snow on the tops only
      col = B.snowy ? mix(snow, grassB, 0.35f + 0.4f * patch + 0.3f * fine) : snow;
      matOf = mat(Material::Snow);
    } else {
      float low = smoothstep(ry0 + (ry1 - ry0) * 0.3f + 5, ry0 - 5, m.y);  // lusher low down
      col = mix(grassA, grassB, patch * 0.8f + 0.5f);
      col = mix(col, meadow, low * 0.6f);
      col = mix(col, grassDark, smoothstep(0.85f, 0.65f, n.y));
      if (m.y > rockLine - 15) col = mix(col, turf, 0.35f);
      if (B.fields && n.y > 0.9f && dist > halfW + 5 && coarse < 0.2f) {
        // A patchwork of fields on a grid turned to the land.
        float edge;
        int f = fieldAt(m.x, m.z, seed, B.lavender, &edge);
        if (f >= 0 && edge < 0.46f) {
          Color crop = fieldCols[f];
          // Where the lavender stands in rows by the road (see the rows in
          // scenery.cpp) the ground is the bare stony earth between them;
          // further off, where there are no rows, the land's colour is the crop.
          if (f == 4 && B.lavender) crop = mix(lavenderEarth, crop, smoothstep(75, 95, dist));
          col = mix(crop, col, 0.15f * fine);
        }
      }
      // On a coast: inland of the trail, fields (the heath is the cliff
      // top's); seaward, bracken greens the steep slope down to the cliffs.
      float cz = coast.on && coarse <= 0 ? coastAt(m.x, m.z) : -1;
      float heathHere = coast.on ? (cz >= 0 ? 1.0f : 1 - smoothstep(25, 80, dist)) : 1.0f;
      if (B.heath && heathHere > 0) {
        float hp = fbm(m.x * 0.03f, m.z * 0.03f, seed + 45, 2);
        col = mix(col, hp > 0 ? heather : peat, smoothstep(0.05f, 0.35f, std::fabs(hp)) * (coast.on ? 0.35f : 0.55f) * (1 - coarse * 0.6f) * heathHere);
      }
      if (cz >= 0 && cz <= 1) col = mix(col, mix(hex(0x5a7a2c), hex(0x6b6a34), fine), smoothstep(0.93f, 0.78f, n.y) * 0.65f);
      if (B.id == BiomeId::Autumn) {
        // October, after photos of beech and oak woods: the grass has gone
        // over, tawny, not a summer lawn; under the woods (where the trees
        // stand: scenery.cpp's forest patches, its seed 101 on from ours)
        // the floor is fallen leaves, russet and brown, to the wood's edge,
        // and out in the open they lie in drifts.
        float wood = smoothstep(0.25f, 0.6f, woodsAt(c, m.x, m.z));
        Color litter = mix(leaves, hex(0x6e4a2e), 0.45f + 0.4f * fine);
        col = mix(col, hex(0xa89a5c), 0.4f);
        // (A real place's open heath: rust under the bracken, and the turf
        // between its drifts grazed short and still green; no leaves blow there.)
        const float heath = real && !real->invented && real->land->heath.covers(m.x + c.placeX, m.z + c.placeZ) ? real->land->heath.at(m.x + c.placeX, m.z + c.placeZ) : 0.0f;
        col = mix(col, litter, std::max(wood * 0.75f, smoothstep(0.15f, 0.45f, patch) * 0.4f * (1 - heath)));
        if (heath > 0) {
          col = mix(col, mix(hex(0x7f8a48), hex(0x99904f), fine), 0.6f * heath * (1 - wood));
          col = mix(col, mix(hex(0x84522c), hex(0x6a4326), fine), 0.85f * brackenAt(c, m.x, m.z) * smoothstep(1.0f, 4.0f, dist));
        }
      }
      if (B.id == BiomeId::Spring) {
        // May, after photos of English bluebell woods: the grass fresh and
        // green in the glades; under the trees (the same woods as
        // Autumn's) the floor is carpeted, not bare: bluebells in drifts,
        // a violet haze through the trunks into the distance, wild garlic
        // dark green and starred white in the damp hollows and down the
        // streams, and between them dog's mercury and last year's beech
        // leaves.
        float wood = smoothstep(0.25f, 0.6f, woodsAt(c, m.x, m.z));
        float blue = 0, ram = 0;
        springFloor(m.x, m.z, seed, &blue, &ram);
        float damp = std::max(smoothstep(0.02f, 0.2f, gully), smoothstep(0.02f, 0.3f, wet));
        ram = std::max(ram, damp * 0.85f), blue *= 1 - damp;
        // (Not a lawn: under the canopy the floor is last year's leaves
        // where the flowers aren't, green with dog's mercury in patches. The
        // bluebells are a saturated blue-violet over their own dark leaves,
        // not a grey lilac: the Dirt photo, smooth and tinted, read as
        // tarmac on the Xbox, so the floor keeps the grass photo's texture.)
        Color floor = mix(mix(hex(0x6e5634), hex(0x5a4a2e), fine), hex(0x4f6a2a), 0.25f + 0.35f * smoothstep(-0.2f, 0.4f, patch));
        col = mix(col, floor, wood * 0.85f);
        // (The violet carpet is how a drift reads from far off. Near the
        // road, where the bluebells themselves stand in clumps, the floor
        // between them is their own dark leaves with only a touch of
        // violet: the carpet colour there, under the scanned ground and in
        // shade, made whole areas a flat blue-purple on the Xbox.)
        const float near = 1 - smoothstep(30.0f, 80.0f, dist);
        Color carpet = mix(hex(0x4636a0), hex(0x3e5a30), 0.15f + 0.3f * fine);
        Color leaves = mix(hex(0x3e5a30), hex(0x4a4470), 0.12f + 0.12f * fine);
        col = mix(col, mix(carpet, leaves, near), wood * blue * 0.85f);
        col = mix(col, mix(hex(0x3a6428), hex(0x7e9a6a), 0.25f * fine), wood * ram * 0.8f);
      }
      if (B.id == BiomeId::Alpine && m.y < treeLine + 20) {
        // Under the spruce woods (scenery.cpp's forest patches, its seed
        // 101 on from ours) the floor is dark: needles, moss and shade, so
        // a wood reads as one dark stand with an edge against the bright
        // pasture, as in photos of Swiss valleys, not trees dotted on a lawn.
        float wood = smoothstep(0.3f, 0.65f, smoothstep(-0.15f, 0.2f, fbm(m.x * 0.008f, m.z * 0.008f, seed + 103, 3)));
        wood *= 1 - smoothstep(treeLine - 40, treeLine + 20, m.y);
        col = mix(col, mix(hex(0x3e4a2c), hex(0x5a4a34), 0.3f + 0.4f * fine), wood * 0.75f);
      }
      // The Rainforest's floor: about 1% of the light reaches it through
      // the canopy, so there is no grass under the trees, only a brown
      // litter of fallen leaves and twigs, green with moss and seedlings in
      // patches. (Grass on a river's banks, above, and round a village,
      // where the forest has been cleared. Far out, where only the gaps
      // between the crowns show, it stays the forest's own dark green.)
      if (B.id == BiomeId::Rainforest && m.y > waterY + 1.2f) {
        Color litter = mix(mix(hex(0x4a3a28), hex(0x3a2e22), fine), hex(0x3e4a22), 0.25f + smoothstep(-0.2f, 0.4f, patch) * 0.5f);
        float cleared = dist < 80 ? form.weight(Setting::Village, roadSAt(m.x, m.z)) * (1 - smoothstep(35, 80, dist)) : 0.0f;
        float w = 0.85f * (1 - coarse) * (1 - cleared) * smoothstep(0.45f, 0.65f, n.y);
        col = mix(col, litter, w);
        // (On the Ground slot, the litter's photo (biome.cpp groundLook),
        // not on Dirt with the trail: on one photo the worn line couldn't
        // be told from the floor it runs through, Xbox 2026-12-09.)
        if (w > 0.45f) matOf = mat(Material::Ground);
      }
      // The Savanna (Kenya's bushed grassland in the dry season, after
      // photos of the Mara, Laikipia and Tarangire): not one even gold
      // lawn but tawny grass, rust where the red oat grass is in seed,
      // straw-pale where it is grazed short, greener in the hollows where
      // the water lies longest; and the red earth showing through in bare
      // patches, along the game paths and round the termite mounds.
      if (B.id == BiomeId::Savanna && m.y > waterY + 0.8f) {
        float rust = fbm(m.x * 0.011f, m.z * 0.011f, seed + 131, 3), grazed = fbm(m.x * 0.03f, m.z * 0.03f, seed + 132, 2);
        col = mix(col, mix(hex(0xb08a4c), hex(0x9c6a3e), 0.4f + 0.4f * fine), smoothstep(0.0f, 0.35f, rust) * 0.55f);
        col = mix(col, mix(hex(0xd2c08a), hex(0xc4b07a), fine), smoothstep(0.1f, 0.4f, grazed) * 0.45f);
        col = mix(col, hex(0x8f8f4e), smoothstep(-0.25f, -0.5f, rust) * 0.45f * (1 - coarse));
        // (In small scattered patches, not sheets: a few metres across.)
        float bare = fbm(m.x * 0.09f, m.z * 0.09f, seed + 133, 3) + 0.3f * (fine - 0.5f);
        float w = smoothstep(0.36f, 0.5f, bare) * smoothstep(0.8f, 0.9f, n.y) * (1 - 0.6f * coarse);
        col = mix(col, mix(hex(0xa4583a), hex(0x8a4a30), fine), 0.75f * w);
        if (w > 0.5f) matOf = mat(Material::Dirt);
      }
      // Rotorua (the Volcano stage; reference photos of the Whakarewarewa
      // Forest): forest from end to end, so the floor is what falls from
      // it. Under the redwood groves a deep layer of rusty needles and bark
      // fibre with hardly a plant in it; under the pines and the bush a
      // darker brown litter, ferns and moss through it; grass only out in
      // the open by the lakes. (Far out, where only gaps between the crowns
      // show, it stays the bush's dark green.) And where the ground steams:
      // grey mud and white sinter stained ochre and rust with sulphur and
      // iron, bleached bare soil round it where the stunted kanuka grows.
      if (B.id == BiomeId::Volcano && m.y > waterY + 0.8f) {
        const float grove = rotoruaGroves(m.x, m.z, c.seed);
        Color litter = mix(mix(hex(0x5a4630), hex(0x4a3c2a), fine), hex(0x46532a), 0.08f + 0.17f * smoothstep(-0.2f, 0.4f, patch));
        Color needles = mix(hex(0x7a4a2c), hex(0x5e3a24), 0.3f + 0.5f * fine);
        litter = mix(litter, needles, grove);
        const float open = smoothstep(0.2f, 0.5f, fbm(m.x * 0.009f, m.z * 0.009f, c.seed + 165, 2)) * smoothstep(waterY + 14, waterY + 2, m.y);
        float w = 0.85f * (1 - coarse) * (1 - open) * smoothstep(0.45f, 0.65f, n.y);
        col = mix(col, litter, w);
        const float geo = rotoruaGeo(m.x, m.z, c.seed);
        if (geo > 0) {
          const float stain = fbm(m.x * 0.06f, m.z * 0.06f, seed + 167, 2);
          Color bare = mix(hex(0x8c8270), hex(0x77705f), fine);
          Color sinter = mix(mix(hex(0xc4c0b4), hex(0x948f84), 0.35f + 0.5f * fine), hex(0xc8a04a), smoothstep(0.15f, 0.4f, stain) * 0.7f);
          sinter = mix(sinter, hex(0x9a5a36), smoothstep(-0.25f, -0.45f, stain) * 0.6f);
          col = mix(col, bare, smoothstep(0.0f, 0.3f, geo) * 0.9f);
          col = mix(col, sinter, smoothstep(0.45f, 0.75f, geo));
          if (geo > 0.55f) matOf = mat(Material::Dirt);
        }
      }
      if (B.petals && m.y < treeLine - 60) col = mix(col, hex(0xf6bdd0), smoothstep(0.1f, 0.26f, patch) * (0.9f - 0.3f * fine));
      // The Schoorl dunes (reference photos): grown over, not bare. Out in
      // the open, grey dune grassland, straw and grey-green, with heath in
      // patches (crowberry nearly black-green, heather brown) more on the
      // sheltered north faces; under the pine plantations a floor of rusty
      // needles with the pale sand showing through; and where the wind has
      // broken through (schoorlBlowout, and the steepest faces) bare sand,
      // lime-poor and nearly white, greyer where it's packed or damp.
      if (B.dunes && m.y > waterY + 0.8f) {
        const float wood = schoorlWoods(m.x, m.z, c.seed);
        const float hp = fbm(m.x * 0.025f, m.z * 0.025f, seed + 195, 2);
        const float northy = smoothstep(0.0f, 0.5f, -n.z) * smoothstep(0.98f, 0.85f, n.y);  // (z is south: -z faces north)
        Color crow = mix(hex(0x3a4128), hex(0x2e3520), fine), heath = mix(hex(0x6a5644), hex(0x76604a), fine);
        Color open = mix(col, hp > 0 ? crow : heath, smoothstep(0.05f, 0.3f, std::fabs(hp) + 0.25f * northy) * 0.75f * (1 - 0.5f * coarse));
        Color needles = mix(mix(hex(0x84593a), hex(0x6a4a32), 0.3f + 0.5f * fine), hex(0xb8a688), 0.18f * std::max(0.0f, patch));
        const float under = smoothstep(0.35f, 0.75f, wood) * (1 - 0.5f * coarse);
        col = mix(open, needles, under * 0.9f);
        // Bare sand: in the blowouts (fewer under the trees, which hold it),
        // down the steepest faces, and in a margin along a pool's shore.
        const float blow = schoorlBlowout(m.x, m.z, c.seed) * (1 - 0.75f * under);
        const float steep = smoothstep(0.8f, 0.66f, n.y) * smoothstep(-0.2f, 0.25f, patch);
        const float bare = std::max(blow, steep);
        if (bare > 0) {
          Color sandC = mix(mix(sand, hex(0xd2c8b2), 0.4f * fine), hex(0xbfb49c), smoothstep(0.9f, 0.75f, n.y) * 0.3f);
          col = mix(col, sandC, smoothstep(0.0f, 0.6f, bare));
          if (bare > 0.5f) matOf = mat(Material::Sand);
        }
        if (under > 0.6f && bare < 0.3f) matOf = mat(Material::Ground);  // (the needles photo: groundLook)
      }
      // An oasis: green round the water, in the sand.
      // Red sand drifted into the hollows on the canyon floor (the rest is
      // stony soil).
      if (B.terraces && patch < -0.2f && n.y > 0.95f && dist > halfW + 2) matOf = mat(Material::Sand);
      if (B.oasis > 0) col = mix(col, hex(0x86a858), smoothstep(waterY + B.oasis * 0.8f, waterY + 1.2f, m.y) * (0.75f - 0.2f * fine));
      if (trail && dist < 60 && coarse <= 0 && !B.snowy) {
        // Singletrack in the woods: under the trees the ground is darker,
        // leaf litter and bare earth more than grass.
        float w = form.weight(Setting::Woods, roadSAt(m.x, m.z)) * (1 - smoothstep(25, 60, dist));
        col = mix(col, mix(grassDark, B.id == BiomeId::Autumn ? hex(0x9a6a3a) : B.id == BiomeId::Spring ? hex(0x5a4a30) : hex(0x6e5a3c), 0.35f + 0.3f * fine), 0.6f * w);
      }
    }
    if (m.y > waterY) col = farVolcano.colour(volcano.colour(col, m.x, m.z, fine), m.x, m.z, fine);
    return col;
  };
  // How worn the land is at a vertex (erosion.h; -1 a spur's crest .. 1 a
  // gully's floor): from the block's grid, or the far land's own points.
  std::unordered_map<uint64_t, float> farCrease;
  auto bitsOf = [](float x, float z) {
    uint32_t a, b;
    std::memcpy(&a, &x, 4), std::memcpy(&b, &z, 4);
    return (uint64_t(a) << 32) | b;
  };
  auto creaseAt = [&](Vector3 p, bool far) -> float {
    if (far) {
      auto it = farCrease.find(bitsOf(p.x, p.z));
      return it == farCrease.end() ? 0.0f : it->second;
    }
    if (crease_.empty()) return 0;
    const int x = std::clamp(int(std::lround((p.x - minX) / cell_)), 0, nx_ - 1), z = std::clamp(int(std::lround((p.z - minZ) / cell_)), 0, nz_ - 1);
    return crease_[size_t(z) * size_t(nx_) + size_t(x)];
  };
  // Worn land coloured by it: the gullies' floors darker and greener (wetter,
  // the soil deeper), the spurs' crests paler and barer. (Shape alone barely
  // showed from the trail: Andy, 17 Dec.)
  auto wornTint = [&](Color col, Vector3 p, float crease) {
    if (crease == 0 || B.snowy || B.dunes || p.y < waterY + 1) return col;
    if (crease > 0) return shade(mix(col, grassDark, 0.3f * crease), 1 - 0.16f * crease);
    return shade(mix(col, mix(col, rockA, 0.5f), 0.25f * -crease), 1 + 0.1f * -crease);
  };
  // A block triangle's colour (or with smooth shading, a vertex's) from
  // where it is, its (upward) normal and `fine`, its speckle (0..1).
  auto blockColour = [&](Vector3 m, Vector3 n, float fine) {
    float dist = roadDistAt(m.x, m.z);
    float patch = fbm(m.x * 0.02f, m.z * 0.02f, seed + 21, 3);
    return wornTint(shade(colourOf(m, n, dist, fine, patch), 0.95f + 0.1f * fine), m, creaseAt(m, false));
  };
  gc_.assign(size_t(nx_) * size_t(nz_), Color{128, 128, 128, 255});
  gm_.assign(size_t(nx_) * size_t(nz_), groundMat);
  // Where the triangles really are (the vertices nudged sideways, each
  // cell split one way or the other), so surfaceAt can say where the drawn
  // land is rather than the grid's smooth guess at it: on a steep slope
  // the two differ by a metre or more, and whatever stood on the guess
  // hung in the air (or sank) by that much. (See surfaceAt.)
  vx_.resize(size_t(nx_) * size_t(nz_)), vz_.resize(vx_.size()), flip_.assign(vx_.size(), 0);
  for (int z = 0; z < nz_; z++)
    for (int x = 0; x < nx_; x++) {
      size_t k = size_t(z) * size_t(nx_) + size_t(x);
      Vector3 v = vert(x, z);
      vx_[k] = v.x, vz_[k] = v.z;
      flip_[k] = hash01(x, z, seed + 5) > 0.5f;
    }
  // Each cell's two triangles and their colours, on every core (the
  // colours are the slow part), then into the soup in the grid's order.
  struct CellTris {
    Vector3 v[2][3];
    Color col[2];
    uint8_t mat[2];
  };
  std::vector<CellTris> cellTris(size_t(nx_ - 1) * size_t(std::max(0, nz_ - 1)));
  loadRows(nz_ - 1, [&](int z) {
    for (int x = 0; x + 1 < nx_; x++) {
      CellTris& ct = cellTris[size_t(z) * size_t(nx_ - 1) + size_t(x)];
      Vector3 v00 = vert(x, z), v10 = vert(x + 1, z), v01 = vert(x, z + 1), v11 = vert(x + 1, z + 1);
      bool flip = flip_[size_t(z) * size_t(nx_) + size_t(x)];
      Vector3 tris[2][3] = {{v00, v01, v10}, {v10, v01, v11}};
      if (flip) {
        tris[0][0] = v00, tris[0][1] = v01, tris[0][2] = v11;
        tris[1][0] = v00, tris[1][1] = v11, tris[1][2] = v10;
      }
      for (int t = 0; t < 2; t++) {
        Vector3 a = tris[t][0], b = tris[t][1], cc = tris[t][2];
        Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(cc, a)));
        if (n.y < 0) n = Vector3Negate(n);
        Vector3 m = Vector3Scale(Vector3Add(Vector3Add(a, b), cc), 1.0f / 3);
        ct.col[t] = blockColour(m, n, hash01(x * 2 + t, z, seed + 31));
        ct.mat[t] = matOf;
        ct.v[t][0] = a, ct.v[t][1] = b, ct.v[t][2] = cc;
      }
    }
  });
  for (int z = 0; z + 1 < nz_; z++)
    for (int x = 0; x + 1 < nx_; x++) {
      const CellTris& ct = cellTris[size_t(z) * size_t(nx_ - 1) + size_t(x)];
      for (int t = 0; t < 2; t++) {
        const Vector3 a = ct.v[t][0], b = ct.v[t][1], cc = ct.v[t][2];
        soup_.at(Vector3Scale(Vector3Add(Vector3Add(a, b), cc), 1.0f / 3)).tri(a, b, cc, ct.col[t], ct.mat[t]);
      }
      gc_[size_t(z) * size_t(nx_) + size_t(x)] = ct.col[0], gm_[size_t(z) * size_t(nx_) + size_t(x)] = ct.mat[0];
    }
  cellTris = {};

  vc_ = gc_, vm_ = gm_;
  hc_ = h_;
  // The land beyond the block, out to the horizon: rings of ever bigger
  // triangles round it, the first ring sharing the block's own edge
  // vertices so there is no seam. Near the block the land carries on as
  // it was; further out it settles to the country's general lie, with
  // hills, and the biome's mountain ranges (or the open sea) rising out of
  // the haze. Haze hides the outer edge (horizonStart..horizonEnd).
  {
    // The block's edge as a closed loop, and where along it (0..1) each point is.
    std::vector<Vector3> rim;
    for (int x = 0; x < nx_ - 1; x++) rim.push_back(vert(x, 0));
    for (int z = 0; z < nz_ - 1; z++) rim.push_back(vert(nx_ - 1, z));
    for (int x = nx_ - 1; x > 0; x--) rim.push_back(vert(x, nz_ - 1));
    for (int z = nz_ - 1; z > 0; z--) rim.push_back(vert(0, z));
    // The same loop through the land's broad shape (the road's heights smeared out).
    std::vector<float> rimBase;
    for (int x = 0; x < nx_ - 1; x++) rimBase.push_back(base[size_t(x)]);
    for (int z = 0; z < nz_ - 1; z++) rimBase.push_back(base[size_t(z) * size_t(nx_) + size_t(nx_ - 1)]);
    for (int x = nx_ - 1; x > 0; x--) rimBase.push_back(base[size_t(nz_ - 1) * size_t(nx_) + size_t(x)]);
    for (int z = nz_ - 1; z > 0; z--) rimBase.push_back(base[size_t(z) * size_t(nx_)]);
    const int P = int(rim.size());
    std::vector<float> ru(static_cast<size_t>(P) + 1, 0.0f);
    for (int i = 1; i <= P; i++) {
      Vector3 p = rim[size_t(i - 1)], q = rim[size_t(i % P)];
      ru[size_t(i)] = ru[size_t(i - 1)] + std::hypot(q.x - p.x, q.z - p.z);
    }
    const float rimLen = ru[size_t(P)];
    for (float& u : ru) u /= rimLen;
    // The general lie of the land along the edge: its broad shape smoothed
    // over about a twelfth of the way round each side.
    std::vector<float> lie(static_cast<size_t>(P));
    {
      std::vector<double> sum(size_t(3 * P) + 1, 0);  // the loop three times over
      for (int i = 0; i < 3 * P; i++) sum[size_t(i) + 1] = sum[size_t(i)] + rimBase[size_t(i % P)];
      const int w = std::min(std::max(1, P / 12), P - 1);
      for (int i = 0; i < P; i++)
        lie[size_t(i)] = float((sum[size_t(P + i + w) + 1] - sum[size_t(P + i - w)]) / double(2 * w + 1));
    }
    // Position and lie on the edge at u, by straight lines between edge points.
    auto onRim = [&](float u, float* lieOut) {
      u -= std::floor(u);
      int i = int(std::upper_bound(ru.begin(), ru.end(), u) - ru.begin()) - 1;
      i = std::clamp(i, 0, P - 1);
      float t = (u - ru[size_t(i)]) / std::max(1e-9f, ru[size_t(i) + 1] - ru[size_t(i)]);
      Vector3 p = Vector3Lerp(rim[size_t(i)], rim[size_t((i + 1) % P)], t);
      *lieOut = lie[size_t(i)] + (lie[size_t((i + 1) % P)] - lie[size_t(i)]) * t;
      return p;
    };

    const float cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
    const float halfMin = std::min(maxX - minX, maxZ - minZ) / 2;
    const float size = std::max(maxX - minX, maxZ - minZ);
    reach = std::max(8000.0f, 4.0f * size);
    horizonStart = halfMin + reach * 0.55f;
    horizonEnd = halfMin + reach * 0.97f;
    centreX = cx, centreZ = cz;

    // Rings: close together by the block, further apart (and with fewer
    // points round) going out.
    // (Closer together where the land is worn (erosion.h), so its gullies
    // show on the mountainsides a few kilometres off: every 1.15 times the
    // last, the rings were 150 m apart a kilometre out.)
    const bool wear = gErosion && !real && !B.dunes && !B.terraces;
    const float grow = wear ? kSkirtGrowWorn : 1.15f;
    std::vector<float> ringD = {0};
    for (float d = 0, step = cell_ * 2; d < reach;) {
      d = std::min(reach, d + step);
      ringD.push_back(d);
      step *= grow;
    }
    // The country's own lie at (px, pz), d out from the block's edge point e.
    auto country = [&](Vector3 e, float lieY, float px, float pz, float d) {
      // A real place: the country round about as surveyed (Terrain 50),
      // from the block's edge on.
      if (real) return e.y + (real->height(px + realO.x, pz + realO.y) - realY0 - e.y) * smoothstep(0, 60, d);
      // The block's own recipe carried on: its hills, and the mountains
      // it raises towards its edges (the same noise, so they run on across
      // the seam), giving way further out to bigger, broader ranges.
      float h = lieY + fbm(px * 0.0045f, pz * 0.0045f, seed, 4) * (22 + 0.25f * (lieY - ry0)) * B.relief * form.relief;
      float open = form.mountains(px - cx, pz - cz);
      float nearM = (110 + 130 * crests(px * 0.006f, pz * 0.006f, seed + 17, 4)) * B.mountains * open;
      h += nearM * (1 - smoothstep(250, 1400, d));
      float ranges = crests(px * 0.0011f, pz * 0.0011f, seed + 53, 5);
      h += smoothstep(400, 2500, d) * B.mountains * (60 + 520 * ranges * ranges) * (0.12f + 0.88f * open);
      if (B.dunes) h += duneHeight(px, pz, seed);
      if (coast.on) {
        // The coast runs on out of sight both ways, headland after
        // headland into the haze; the sea beyond it, the country behind.
        float at, q, along;
        coast.locate(px, pz, &at, &q, &along);
        float s = along + at * coast.step;
        float edge = coast.value(coast.edge, at) + std::fabs(along) * 0.05f +
                     (along != 0 ? 1.0f : smoothstep(150, 600, d)) * 260 * fbm(s / 900.0f, 7.5f, seed + 215, 3);
        float top = waterY + 30 + 55 * (0.5f + 0.5f * fbm(s / 700.0f, 9.5f, seed + 217, 2));
        float land = std::max(std::min(h, top + std::max(0.0f, edge - q) * 0.4f), waterY + 3 + std::min(top - waterY - 3, 0.05f * (edge - q)));
        h = q < edge ? land : waterY - 35;
      } else if (B.sea) {
        // Open sea, with the odd island.
        float isle = smoothstep(0.62f, 0.85f, ridged(px * 0.0016f, pz * 0.0016f, seed + 55, 3));
        h = waterY - 35 + isle * (60 + 80 * B.mountains);
        if (float cone = volcano.height(px, pz)) h = std::max(h, std::max(h, volcano.foot - 15) + cone);
        if (float cone = farVolcano.height(px, pz)) h = std::max(h, farVolcano.foot + cone);
        if (B.fjord)
          if (float wall = fjordWall(px, pz, d, seed)) h = std::max(h, waterY - 35 + wall);
      } else {
        // No lakes out here: they would flicker against the land at this distance.
        h = std::max(h, waterY + 2 + d * 0.004f);
      }
      return h;
    };
    // The country worn as the block is (erosion.h), by its own slope there;
    // only the gullies big enough for the rings' spacing to draw.
    ErosionParams skirtWear = wornFor(B);
    auto height = [&](Vector3 e, float lieY, float px, float pz, float d, float spacing, float* crease) {
      float h = country(e, lieY, px, pz, d);
      *crease = 0;
      if (wear && h > waterY + 2) {
        const float g = std::max(60.0f, spacing);  // (the broad fall of the hillside: by its small knobs the gullies wandered every way)
        Vector2 grad{(country(e, lieY, px + g, pz, d) - country(e, lieY, px - g, pz, d)) / (2 * g),
                     (country(e, lieY, px, pz + g, d) - country(e, lieY, px, pz - g, d)) / (2 * g)};
        ErosionParams ep = skirtWear;
        ep.sample = spacing;
        // (Never cut below the water: no gully mouths flooded into lakes out there.)
        const Eroded worn = erode(px, pz, grad, seed + 101, ep);
        h = std::max(h + worn.dh, std::min(h, waterY + 2));
        // (Its colour fades in from the block's edge with its height.)
        *crease = worn.crease * smoothstep(0, 90, d);
      }
      if (real) return h;
      // Start exactly at the block's edge, and rise from it as a hillside
      // does, not straight up.
      // (The red-rock country keeps its walls: there cliffs are the place.)
      h = e.y + (h - e.y) * smoothstep(0, B.terraces ? 90.0f : std::max(90.0f, std::fabs(h - e.y) * 1.6f), d);
      if (B.terraces) {
        const float step = 7.5f + std::min(d * 0.004f, 20.0f);  // bigger mesas further out
        float f = (h - waterY - 1.5f) / step, fl = std::max(0.0f, std::floor(f));
        float stepped = waterY + 1.5f + (fl + smoothstep(0.72f, 1.0f, f - fl)) * step;
        h += (stepped - h) * smoothstep(0, 60, d);
      }
      return h;
    };
    // How wooded the skirt is at a point, 0..1 (soft-edged, so world_ps
    // can fade the crowns in across a wood's edge): the forest's patches;
    // Rotorua's forest everywhere above the water; Schoorl's plantations.
    auto woodsAt = [&](Vector3 m, Vector3 nrm) {
      float w = 0;
      if (B.forest > 0 && !B.snowy && !B.dunes && B.oasis <= 0 && m.y > waterY + 3) {
        const float f = fbm(m.x * 0.0035f, m.z * 0.0035f, seed + 57, 3), t = 0.35f - 0.25f * std::min(B.forest, 1.5f);
        // (Forest clings to the valley sides up to about 40 degrees, as the
        // Alps' and Norway's do; only crags stay bare.)
        // Out in the skirt the mountains' forest goes on up their sides
        // to a treeline a few hundred metres over the valley (as in the
        // Alps and Norway), not the block's, set just above the road.
        const float line = treeLine + (B.id == BiomeId::Alpine || B.fjord ? 220.0f : 0.0f) + 40 * fbm(m.x * 0.004f, m.z * 0.004f, seed + 64, 2);
        w = smoothstep(t - 0.16f, t + 0.16f, f) * smoothstep(0.55f, 0.78f, nrm.y) * (1 - smoothstep(line - 90, line, m.y));  // (wide ramps: the woods thin out, not stop at a line)
      }
      if (B.id == BiomeId::Volcano && m.y > waterY + 3) w = std::max(w, smoothstep(0.4f, 0.5f, nrm.y) * smoothstep(waterY + 3, waterY + 12, m.y));
      if (B.dunes && m.y > waterY + 1) w = std::max(w, smoothstep(0.35f, 0.7f, schoorlWoods(m.x, m.z, c.seed)));
      return w;
    };
    // A skirt triangle's colour from its centre and its (upward) normal.
    auto skirtColour = [&](Vector3 m, Vector3 nrm, float crease) {
      // Big far triangles take less of the speckle, or they look patchy.
      float out = std::hypot(m.x - cx, m.z - cz) - halfMin;
      float fine = 0.5f + (hash01(int(std::floor(m.x)), int(std::floor(m.z)), seed + 31) - 0.5f) *
                              (1 - 0.75f * smoothstep(100, 1500, out));
      // Colour by a gentler slope than the facet's: each big facet is a
      // whole hillside, and by its own slope they flick rock, snow, rock.
      float coarse = smoothstep(20, 300, out);
      // The large-scale noise at a scale to match the triangles, or it flickers between neighbours.
      float patch = fbm(m.x * (0.02f - 0.017f * coarse), m.z * (0.02f - 0.017f * coarse), seed + 21, 3);
      Vector3 soft = Vector3Normalize({nrm.x * (1 - 0.35f * coarse), nrm.y, nrm.z * (1 - 0.35f * coarse)});
      Color col = colourOf(m, soft, FLT_MAX, fine, patch, coarse);
      // A fjord's far walls: bare rock from the water up, green only on
      // the ledges and shoulders that lie back. (By the softened slope, its
      // faces came out green, and the green ran up each one in a streak:
      // pale curtains hanging in the haze.)
      if (B.fjord && coarse > 0.5f && m.y > waterY + 20 && nrm.y < 0.8f && m.y < snowLine + patch * 25 + 120 * coarse)
        col = mix(mix(rockA, rockB, fine), grassDark, 0.25f * smoothstep(0.6f, 0.8f, nrm.y));
      if (B.fields && coarse >= 0.2f && soft.y > 0.9f) {
        // Farmland far off: a soft wash of the fields' colours.
        float f = fbm(m.x * 0.004f, m.z * 0.004f, seed + 59, 2);
        col = mix(col, f > 0 ? fieldCols[B.lavender ? 4 : 0] : fieldCols[B.lavender ? 0 : 2], std::fabs(f) * 0.6f);
      }
      // Woods: from afar the trees read as darker patches on the green
      // (and world_ps farCover draws their crowns, by woodsAt).
      if (float w = woodsAt(m, nrm); w > 0)
        col = mix(col, B.id == BiomeId::Autumn ? hex(0x8e5a30) : B.id == BiomeId::Spring ? hex(0x6a8a34) : shade(grassDark, 0.7f), 0.4f * w);  // (russet and gold in October; May's lime green)
      // Rotorua: the forest goes on beyond the block, and from above or far
      // off only its crowns show, dark green over the brown floor. (Bare,
      // the skirt was a bright green lawn round the wooded block, its edge a
      // hard line across the overview: Xbox 0.1.454.56.)
      if (B.id == BiomeId::Volcano && m.y > waterY + 3 && nrm.y > 0.45f) {
        Color crowns = mix(mix(hex(0x2a3822), hex(0x34402a), fine), hex(0x4a3c2a), 0.25f + 0.2f * smoothstep(-0.3f, 0.3f, patch));
        col = mix(col, crowns, 0.9f * smoothstep(0.0f, 0.6f, coarse) * smoothstep(waterY + 3, waterY + 12, m.y));
      }
      // The Schoorl dunes far off: the pine plantations as dark crowns, the
      // open dune grey-green and brown with heath, the blowouts pale.
      if (B.dunes && m.y > waterY + 1) {
        const float wood = schoorlWoods(m.x, m.z, c.seed);
        Color crowns = mix(hex(0x27321f), hex(0x323c28), fine);
        col = mix(col, crowns, 0.85f * smoothstep(0.35f, 0.7f, wood));
        col = mix(col, sand, 0.6f * schoorlBlowout(m.x, m.z, c.seed) * (1 - smoothstep(0.3f, 0.6f, wood)));
      }
      return wornTint(shade(col, 0.95f + 0.1f * fine), m, crease);
    };
    // Every ring's points first, on every core (the worn country's
    // heights are the slow part), then the rings stitched in order.
    std::vector<std::vector<Vector3>> rings(ringD.size());
    std::vector<std::vector<float>> ringU(ringD.size()), ringC(ringD.size());
    loadRows(int(ringD.size()) - 1, [&](int r) {
      const size_t k = size_t(r) + 1;
      float d = ringD[k];
      float step = d - ringD[k - 1];
      int n = int((rimLen + 6.2832f * d) / (step * 1.2f));
      n = std::clamp(n, 200, P);
      std::vector<Vector3>& pts = rings[k];
      std::vector<float>& us = ringU[k];
      std::vector<float>& cs = ringC[k];
      pts.resize(size_t(n));
      us.resize(size_t(n));
      cs.resize(size_t(n));
      for (int j = 0; j < n; j++) {
        float u = float(j) / float(n), lieY;
        Vector3 e = onRim(u, &lieY);
        Vector2 dir = Vector2Normalize({e.x - cx, e.z - cz});
        float px = e.x + dir.x * d, pz = e.z + dir.y * d;
        pts[size_t(j)] = {px, height(e, lieY, px, pz, d, step * 1.1f, &cs[size_t(j)]), pz};
        us[size_t(j)] = u;
      }
    });
    for (size_t k = 1; k < ringD.size(); k++)
      for (size_t j = 0; j < rings[k].size(); j++)
        if (ringC[k][j] != 0) farCrease[bitsOf(rings[k][j].x, rings[k][j].z)] = ringC[k][j];
    std::vector<Vector3> prev = rim, cur;
    std::vector<float> prevU(ru.begin(), ru.end() - 1), curU;
    float farX0 = minX, farX1 = maxX, farZ0 = minZ, farZ1 = maxZ;
    for (size_t k = 1; k < ringD.size(); k++) {
      cur.swap(rings[k]);
      curU.swap(ringU[k]);
      const int n = int(cur.size());
      for (const Vector3& p : cur) {
        farX0 = std::min(farX0, p.x), farX1 = std::max(farX1, p.x);
        farZ0 = std::min(farZ0, p.z), farZ1 = std::max(farZ1, p.z);
      }
      // Stitch the two rings by how far round each point is.
      auto tri = [&](Vector3 a, Vector3 b, Vector3 c) {
        Vector3 nrm = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(c, a)));
        if (nrm.y < 0) nrm = Vector3Negate(nrm);
        Vector3 m = Vector3Scale(Vector3Add(Vector3Add(a, b), c), 1.0f / 3);
        Color col = skirtColour(m, nrm, (creaseAt(a, true) + creaseAt(b, true) + creaseAt(c, true)) / 3);
        skirt_.at(m).tri(a, b, c, col, matOf);
      };
      const int na = int(prev.size()), nb = n;
      int i = 0, j = 0;
      while (i < na || j < nb) {
        float ua = i < na ? (i + 1 < na ? prevU[size_t(i + 1)] : 1.0f) : 2.0f;
        float ub = j < nb ? (j + 1 < nb ? curU[size_t(j + 1)] : 1.0f) : 2.0f;
        Vector3 a = prev[size_t(i % na)], b = cur[size_t(j % nb)];
        if (ua <= ub) {
          tri(a, prev[size_t((i + 1) % na)], b);
          i++;
        } else {
          tri(a, cur[size_t((j + 1) % nb)], b);
          j++;
        }
      }
      prev.swap(cur);
      prevU.swap(curU);
    }
    if (smooth) {
      // Smooth shading. Each vertex takes the average facing of the
      // triangles round it (weighted by their area), across the block and
      // the skirt alike so there's no seam between them, and is coloured
      // by itself, so colours blend across each triangle instead of
      // changing at its edges. A vertex is found by its exact position:
      // the triangles sharing it copied the same floats.
      struct Key {
        uint32_t x, y, z;
        bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
      };
      struct KeyHash {
        size_t operator()(const Key& k) const { return (size_t(k.x) * 73856093u) ^ (size_t(k.y) * 19349663u) ^ (size_t(k.z) * 83492791u); }
      };
      struct Vert {
        Vector3 n{0, 0, 0};
        Color c[2]{};
        uint8_t m[2]{};  // and its photo material, so materials blend across triangles too
        bool have[2]{false, false};  // c[0] is its colour in the block, c[1] in the skirt
      };
      auto keyOf = [](Vector3 p) {
        Key k;
        std::memcpy(&k.x, &p.x, 4), std::memcpy(&k.y, &p.y, 4), std::memcpy(&k.z, &p.z, 4);
        return k;
      };
      const std::vector<Soup*> parts[2] = {soup_.soups(), skirt_.soups()};
      std::unordered_map<Key, Vert, KeyHash> verts;
      verts.reserve(size_t(nx_) * size_t(nz_) * 2);
      for (auto& list : parts)
        for (Soup* sp : list)
          for (size_t i = 0; i + 2 < sp->pos.size(); i += 3) {
            Vector3 a = sp->pos[i], b = sp->pos[i + 1], cc = sp->pos[i + 2];
            Vector3 f = Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(cc, a));  // length: twice the area
            if (f.y < 0) f = Vector3Negate(f);
            for (Vector3 p : {a, b, cc}) {
              Vert& v = verts[keyOf(p)];
              v.n = Vector3Add(v.n, f);
            }
          }
      // Each vertex's colour where it is first met (in the block, then the
      // skirt), worked out on every core (the colours are the slow part;
      // a colour depends only on the vertex and its finished normal), then
      // given to every copy of it.
      struct Job {
        Vert* v;
        Vector3 p;
        int w;
      };
      std::vector<Job> jobs;
      std::vector<Vert*> refs[2];
      for (int w = 0; w < 2; w++)
        for (Soup* sp : parts[w])
          for (size_t i = 0; i < sp->pos.size(); i++) {
            Vector3 p = sp->pos[i];
            Vert& v = verts[keyOf(p)];
            if (!v.have[w]) {
              v.have[w] = true;
              jobs.push_back({&v, p, w});
            }
            refs[w].push_back(&v);
          }
      const int kJobChunk = 2048;
      loadRows(int((jobs.size() + kJobChunk - 1) / kJobChunk), [&](int chunk) {
        const size_t end = std::min(jobs.size(), size_t(chunk + 1) * kJobChunk);
        for (size_t j = size_t(chunk) * kJobChunk; j < end; j++) {
          const Job& jb = jobs[j];
          Vert& v = *jb.v;
          const Vector3 p = jb.p;
          Vector3 n = Vector3Length(v.n) > 0 ? Vector3Normalize(v.n) : Vector3{0, 1, 0};
          v.c[jb.w] = jb.w == 0 ? blockColour(p, n, hash01(int(std::floor(p.x * 0.5f)), int(std::floor(p.z * 0.5f)), seed + 31))
                                : skirtColour(p, n, creaseAt(p, true));
          v.m[jb.w] = matOf;
        }
      });
      jobs = {};
      for (int w = 0; w < 2; w++) {
        size_t r = 0;
        for (Soup* sp : parts[w]) {
          sp->nrm.resize(sp->pos.size());
          for (size_t i = 0; i < sp->pos.size(); i++) {
            const Vert& v = *refs[w][r++];
            sp->nrm[i] = Vector3Length(v.n) > 0 ? Vector3Normalize(v.n) : Vector3{0, 1, 0};
            sp->col[i] = v.c[w];
            if (!sp->mat.empty() && v.m[w]) sp->mat[i] = v.m[w];
          }
        }
      }
      // (Each grid vertex's, for the channels' skins to match.)
      vn_.assign(vc_.size(), Vector3{0, 1, 0});
      for (int z = 0; z < nz_; z++)
        for (int x = 0; x < nx_; x++) {
          auto it = verts.find(keyOf(vert(x, z)));
          if (it == verts.end() || !it->second.have[0]) continue;
          const size_t k = size_t(z) * size_t(nx_) + size_t(x);
          vc_[k] = it->second.c[0], vm_[k] = it->second.m[0];
          vn_[k] = Vector3Length(it->second.n) > 0 ? Vector3Normalize(it->second.n) : Vector3{0, 1, 0};
        }
    }
    // How high each vertex of the land stands above the water nearest it
    // (the lake or sea, or a river's own level), for the wet band along
    // the waterline (world_ps): carried in the texture coordinates, which
    // only the textured plants otherwise use, as 2 + metres (0: not land).
    // By the vertex, and the land being flat across each triangle as the
    // water is, the shader has it to the centimetre at every pixel, finer
    // than the grid could ever colour it. On the sea the band (the wet sand
    // the tide has left) is wider: there the metres are scaled down.
    {
      const float tide = B.sea ? 1 / 2.5f : 1.0f;
      auto above = [&](Vector3 p) {
        float wy = waterY;
        if (!rw_.empty()) {
          int gx = std::clamp(int(std::lround((p.x - minX) / cell_)), 0, nx_ - 1);
          int gz = std::clamp(int(std::lround((p.z - minZ) / cell_)), 0, nz_ - 1);
          float r = rw_[size_t(gz) * size_t(nx_) + size_t(gx)];
          if (r > wy) return std::clamp(p.y - r, -1.5f, 8.0f);
        }
        return std::clamp((p.y - wy) * tide, -1.5f, 8.0f);
      };
      // (And in the skirt's, how wooded it is there, as 0.05 + 0.4 x 0..1:
      // world_ps farCover; the block's 0 has its own trees.)
      const std::vector<Soup*> parts[2] = {soup_.soups(), skirt_.soups()};
      for (int w = 0; w < 2; w++)
        for (Soup* sp : parts[w]) {
          sp->uv.resize(sp->pos.size());
          const bool hasN = sp->nrm.size() == sp->pos.size();
          for (size_t i = 0; i < sp->pos.size(); i++)
            sp->uv[i] = {2 + above(sp->pos[i]), w == 0 ? 0.0f : 0.05f + 0.4f * woodsAt(sp->pos[i], hasN ? sp->nrm[i] : Vector3{0, 1, 0})};
        }
      vu_.resize(size_t(nx_) * size_t(nz_));
      for (int z = 0; z < nz_; z++)
        for (int x = 0; x < nx_; x++) {
          const size_t k = size_t(z) * size_t(nx_) + size_t(x);
          vu_[k] = 2 + above(Vector3{vx_[k], hc_[k], vz_[k]});
        }
    }
    // The water's surface, one sheet across the block and out to the
    // horizon: the land hides it everywhere but the hollows (and the sea).
    // (Cut to a grid that knows where its shores are, for water_ps:
    // water_sheet.h. Ice, and a land with no lakes, keep the plain one.)
    if (B.frozen || (B.lakes <= 0 && !real)) {
      waterSoup_.quad({farX0, waterY, farZ0}, {farX1, waterY, farZ0}, {farX1, waterY, farZ1}, {farX0, waterY, farZ1}, B.waterTop);
    } else {
      WaterSheetSpec w;
      w.minX = minX, w.minZ = minZ, w.maxX = maxX, w.maxZ = maxZ;
      w.farX0 = std::min(farX0, minX - 1), w.farX1 = std::max(farX1, maxX + 1), w.farZ0 = std::min(farZ0, minZ - 1), w.farZ1 = std::max(farZ1, maxZ + 1);
      w.level = waterY, w.sea = B.sea, w.colour = B.waterTop;
      if (B.sea && !B.cliffs && !B.fjord) w.beachAll = 0.25f, w.beachNone = 0.65f;  // (sand all round, however it shelves)
      w.land = [&](float x, float z) { return heightAt(x, z); };
      // (An island's long shore: coarser, so the sheet goes to the GPU
      // inside one frame's budget, streams and all: kUploadBudget.)
      for (;; w.step *= 1.25f) {
        waterSoup_ = Soup{};
        waterSheet(w, waterSoup_);
        if (waterSoup_.pos.size() <= 42000 || w.step > 20) break;
      }
    }
    waterSheet_ = waterSoup_.pos.size();
  }
  // The streams themselves, each in a channel down its gully's floor.
  // (None in the desert: a dry wash.)
  if (B.lakes > 0 && !B.dunes && !real) gullyStreams(B, seed);
  if (real) {
    // A real place's streams and rivers, where the map has them (drawn
    // downstream, as the channels want them). Where one crosses the trail
    // it's a ford; the river, where no bridge carries the trail over it,
    // is left a gap.
    for (const RealPlace::Line& ln : real->lines) {
      const bool river = ln.kind == "river";
      if (ln.kind == "fall") mapFall(ln.pts, ln.half, realO);
      if (!river && ln.kind != "stream") continue;
      // (On from the foot of its fall: a pool first, churned where the water lands.)
      bool pool = false;
      for (const RealPlace::Line& fl : real->lines)
        pool |= river && fl.kind == "fall" && std::hypot(fl.pts.back().x - ln.pts[0].x, fl.pts.back().y - ln.pts[0].y) < 3;
      const float poolR = 1.7f * ln.half;
      float run = 0;
      ChannelSpec spec;
      spec.water = B.waterTop;
      spec.lake = false;
      auto flush = [&]() {
        if (spec.line.size() > 12) addChannel(spec);
        spec.line.clear(), spec.half.clear(), spec.cut.clear(), spec.depth.clear(), spec.bank.clear(), spec.flow.clear(), spec.group.clear();
        spec.ford = false;
      };
      for (size_t i = 0; i + 1 < ln.pts.size(); i++) {
        const Vector2 a = ln.pts[i], b = ln.pts[i + 1];
        const float len = std::hypot(b.x - a.x, b.y - a.y);
        for (float f = 0; f < len; f += 1, run += 1) {
          const float x = a.x + (b.x - a.x) * f / len - realO.x, z = a.y + (b.y - a.y) * f / len - realO.y;
          const float rd = roadDistAt(x, z);
          if (!inside(x, z, 6) || (river && rd < halfW + 8 && !form.bridgeAt(roadSAt(x, z), 10))) {
            flush();
            continue;
          }
          if (rd < halfW + 3 && !river) spec.ford = true;
          spec.line.push_back({x, 0, z});
          spec.half.push_back(river ? (ln.half > 0 ? ln.half * 0.8f : 3.5f) : 0.6f);
          spec.cut.push_back(river ? 1.0f : 0.35f);
          spec.depth.push_back(river ? 0.6f : 0.25f);
          spec.bank.push_back(river ? 2.5f : 0.9f);
          const float in = pool ? run / (2 * poolR) : 1.0f;  // 0 to 1: across the pool
          spec.flow.push_back(in < 1 ? 2.6f - 1.9f * in : 0.0f);
          spec.group.push_back(in < 1 ? 1 : 0);
          if (in < 1) {
            spec.half.back() = std::max(spec.half.back(), poolR * std::sqrt(std::max(0.0f, 1 - (2 * in - 1) * (2 * in - 1))));
            spec.depth.back() = 1.6f;
          }
        }
      }
      flush();
    }
  }
  if (real && real->invented) {
    // Its lakes: a sheet over them at their own level (water_sheet.h),
    // where the map has one; the land comes up through its edges.
    const HeightGrid& g = real->land->lake;
    int c0 = g.nx, c1 = -1, r0 = g.nz, r1 = -1;
    for (int r = 0; r < g.nz; r++)
      for (int c = 0; c < g.nx; c++)
        if (g.h[size_t(r) * size_t(g.nx) + size_t(c)] > 0) c0 = std::min(c0, c), c1 = std::max(c1, c), r0 = std::min(r0, r), r1 = std::max(r1, r);
    if (c1 >= 0) {
      WaterSheetSpec w;
      w.minX = g.x0 + float(c0 - 1) * g.cell - realO.x, w.maxX = g.x0 + float(c1 + 1) * g.cell - realO.x;
      w.minZ = g.z0 + float(r0 - 1) * g.cell - realO.y, w.maxZ = g.z0 + float(r1 + 1) * g.cell - realO.y;
      w.level = real->lakeY - realY0, w.colour = B.waterTop, w.alone = true, w.step = 10;
      // (Lower ground than the lake's, down the valley, stays dry.)
      w.land = [&](float x, float z) {
        const float y = inside(x, z) ? heightAt(x, z) : real->height(x + realO.x, z + realO.y) - realY0;
        return real->lakeAt(x + realO.x, z + realO.y) > 0 ? y : std::max(y, w.level + 3);
      };
      // (Inside the same upload as the rest, streams and all: kUploadBudget.)
      const Soup before = waterSoup_;
      for (;; w.step *= 1.25f) {
        waterSoup_ = before;
        waterSheet(w, waterSoup_);
        if (waterSoup_.pos.size() - before.pos.size() <= 12000 || w.step > 20) break;
      }
    }
  }
  buildRivers(B);
}

// A river's waterfall, where an invented place's map has it: line, its lip to
// its foot (o: the stage's origin on the map).
void Terrain::mapFall(const std::vector<Vector2>& line, float half, Vector2 o) {
  if (line.size() < 4) return;
  FallPlan f;
  for (size_t i = 0; i < line.size(); i++) {
    const float x = line[i].x - o.x, z = line[i].y - o.y;
    if (!inside(x, z, 12)) return;
    if (i % 2 == 0 || i + 1 == line.size()) f.path.push_back({x, heightAt(x, z), z});
  }
  f.foot = f.path.back();
  f.dir = Vector3Normalize({f.foot.x - f.path.front().x, 0, f.foot.z - f.path.front().z});
  f.half = half;
  f.poolR = 1.6f;  // (the churned corner of the river's pool it lands in)
  f.crosses = false;
  f.roadS = roadSAt(f.foot.x, f.foot.z);
  fallPlans.push_back(std::move(f));
}

void Terrain::buildRivers(const Biome& B) {
  // The rivers' water: a ribbon along each, a little wider than its bed so
  // the banks rise through its edges (the shoreline is where they cross).
  for (const River& rv : form.rivers) {
    if (!rv.rapid.empty()) {
      // A new one: a channel, as the streams are, with its own bed and
      // banks: deep and wide in the pools, shallow over the rapids.
      ChannelSpec spec;
      spec.water = B.waterTop;
      spec.lake = false, spec.river = true;
      auto flush = [&] {
        if (spec.line.size() > 24) addChannel(spec);
        spec.line.clear(), spec.half.clear(), spec.cut.clear(), spec.depth.clear(), spec.bank.clear(), spec.level.clear(), spec.rapid.clear();
      };
      for (size_t i = 0; i + 1 < rv.path.size(); i++) {
        const Vector3 a = rv.path[i], b = rv.path[i + 1];
        const int steps = std::max(1, int(std::lround(std::hypot(b.x - a.x, b.z - a.z))));
        for (int k = 0; k < steps; k++) {
          const float f = float(k) / float(steps);
          const Vector3 p = Vector3Lerp(a, b, f);
          if (!inside(p.x, p.z, rv.half + rv.bank)) {
            flush();
            continue;
          }
          const float fast = rv.along(rv.rapid, float(i) + f);
          spec.line.push_back(p), spec.level.push_back(p.y), spec.rapid.push_back(fast);
          spec.half.push_back(rv.half * (1 - 0.12f * fast));
          spec.cut.push_back(kRiverCut);
          spec.depth.push_back(1.0f - 0.55f * fast);
          spec.bank.push_back(1.6f);
        }
      }
      flush();
      continue;
    }
    const float w = rv.half + 0.3f * rv.bank;
    bool have = false;
    Vector3 pl{}, pr{}, pc{};
    for (size_t i = 0; i < rv.path.size(); i++) {
      const Vector3 p = rv.path[i];
      const Vector3 q = rv.path[std::min(i + 1, rv.path.size() - 1)], o = rv.path[i ? i - 1 : 0];
      Vector3 dir = Vector3Normalize({q.x - o.x, 0, q.z - o.z});
      Vector3 across{-dir.z, 0, dir.x};
      if (!inside(p.x, p.z, w + 1)) {
        have = false;
        continue;
      }
      Vector3 l = Vector3Subtract(p, Vector3Scale(across, w)), r = Vector3Add(p, Vector3Scale(across, w));
      l.y = r.y = p.y;
      if (have) {
        float step = std::max(0.5f, std::hypot(p.x - pc.x, p.z - pc.z));
        float speed = std::clamp(0.6f + 25 * std::max(0.0f, pc.y - p.y) / step, 0.5f, 2.2f);
        waterSoup_.quad(pl, l, r, pr, B.waterTop);
        waterSoup_.uv.resize(waterSoup_.pos.size() - 6, Vector2{0, 0});
        waterSoup_.uv.insert(waterSoup_.uv.end(), 6, Vector2{dir.x * speed, dir.z * speed});
      }
      pl = l, pr = r, pc = p, have = true;
    }
  }
}

void Terrain::addFallRock(Vector3 top, Vector3 foot, Color rock) {
  // Water wears its way down to the rock and keeps it bare: no grass grows
  // where it runs or in its spray, a little wider at the foot than the lip.
  const float ax = foot.x - top.x, az = foot.z - top.z, len2 = std::max(1e-4f, ax * ax + az * az);
  const float x0 = std::min(top.x, foot.x) - 12, x1 = std::max(top.x, foot.x) + 12;
  const float z0 = std::min(top.z, foot.z) - 12, z1 = std::max(top.z, foot.z) + 12;
  const float y0 = std::min(top.y, foot.y) - 3, y1 = std::max(top.y, foot.y) + 3;
  const Color wet = shade(rock, 0.4f);
  for (Soup* sp : soup_.soups())
    for (size_t i = 0; i < sp->pos.size(); i++) {
      const Vector3 p = sp->pos[i];
      if (p.x < x0 || p.x > x1 || p.z < z0 || p.z > z1 || p.y < y0 || p.y > y1) continue;
      const float raw = ((p.x - top.x) * ax + (p.z - top.z) * az) / len2, f = std::clamp(raw, 0.0f, 1.0f);
      float off = std::hypot(p.x - top.x - ax * f, p.z - top.z - az * f);
      // The spray spreads a little toward the foot; past the foot (round
      // the pool) it dies away within a few metres, not out to the road.
      float past = std::max(0.0f, raw - 1) * std::sqrt(len2);
      float half = std::max(0.0f, 3.0f + 2.5f * f - past);
      float k = 1 - smoothstep(half, half + 3.5f, off);
      if (k <= 0) continue;
      Color& c = sp->col[i];
      c = mix(c, wet, k);
      if (k > 0.5f && !sp->mat.empty()) sp->mat[i] = mat(Material::Rock);
      // Wet to the shader too (see the wet band: 2 + metres above the water).
      if (sp->uv.size() == sp->pos.size()) sp->uv[i].x = std::min(sp->uv[i].x, 2.0f + (1 - k) * 0.6f);
    }
}

void Terrain::addFall(const std::vector<std::vector<Vector3>>& strands, const std::vector<Vector3>& lips, Vector3 foot, Color water) {
  // The flow in the texture coordinates (m/s, x and z, the way it runs);
  // water_ps takes anything from 3.4 to 40 m/s for falling water, the
  // core of it at 6. The colour says where in the strand each corner is,
  // for water_ps to thin it out to ragged edges and let it melt into the
  // churn at the foot: red, 0 at its edges and the very top, 1 in its
  // middle; green, how far above the pool (a third of a metre a step, to
  // 255); blue, which strand (its own pattern of threads).
  const float speedAt[4] = {3.6f, 6.5f, 6.5f, 3.6f};
  (void)water;
  for (size_t sIdx = 0; sIdx < strands.size(); sIdx++) {
    const std::vector<Vector3>& ribbon = strands[sIdx];
    const size_t steps = ribbon.size() / 4;
    const uint8_t seedB = uint8_t((sIdx * 97 + 31) & 255);
    auto colourOf = [&](const Vector3& p, int k, size_t row) {
      float mid = (k == 1 || k == 2) ? 1.0f : 0.0f;
      mid *= std::min(1.0f, float(row) / 2.0f);  // (the top comes in thin)
      float above = std::clamp((p.y - foot.y) / 3.0f, 0.0f, 1.0f);
      return Color{uint8_t(255 * mid), uint8_t(255 * above), seedB, 255};
    };
    Vector3 run0{};
    for (size_t i = 0; i + 1 < steps; i++) {
      const Vector3* a = &ribbon[i * 4];
      const Vector3* b = &ribbon[(i + 1) * 4];
      Vector3 mid0 = Vector3Lerp(a[1], a[2], 0.5f), mid1 = Vector3Lerp(b[1], b[2], 0.5f);
      Vector3 run = {mid1.x - mid0.x, 0, mid1.z - mid0.z};
      float len = Vector3Length(run);
      // (Straight down off a lip: the way it was going.)
      run = len > 0.05f ? Vector3Scale(run, 1.0f / len) : run0;
      if (Vector3Length(run) < 0.5f) continue;
      run0 = run;
      for (int k = 0; k < 3; k++) {
        const Vector3 q[4] = {a[k], b[k], b[k + 1], a[k + 1]};
        const float sp[4] = {speedAt[k], speedAt[k], speedAt[k + 1], speedAt[k + 1]};
        const Color qc[4] = {colourOf(a[k], k, i), colourOf(b[k], k, i + 1), colourOf(b[k + 1], k + 1, i + 1), colourOf(a[k + 1], k + 1, i)};
        waterSoup_.quad(q[0], q[1], q[2], q[3], water);
        const size_t n = waterSoup_.pos.size();
        int t6[6] = {0, 1, 2, 0, 2, 3};
        for (int v = 0; v < 6; v++) waterSoup_.col[n - 6 + v] = qc[t6[v]];
        waterSoup_.uv.resize(n - 6, Vector2{0, 0});
        for (int t : t6) waterSoup_.uv.push_back({run.x * sp[t], run.z * sp[t]});
      }
    }
  }
  // Splash where it lands: upright fans crossed round each landing, on
  // which water_ps draws droplets thrown up and falling back (flow 50 m/s,
  // which no water has; the second coordinate, metres along the fan, for
  // the droplets' columns). Red: how thick, 1 in the middle, 0 at the
  // rim; green: height over the landing (a third of a metre a step).
  auto splash = [&](Vector3 c, float r, float h, float most) {
    for (int f = 0; f < 3; f++) {
      float ang = float(f) * 1.0472f + 0.3f;
      Vector3 side{std::cos(ang), 0, std::sin(ang)};
      Vector3 mid{c.x, c.y + h * 0.3f, c.z};
      // (Only the part over the water: there is no depth test in the
      // water's pass, so anything under it would be drawn over it. The
      // rim runs round the arc above the waterline, closed along it.)
      constexpr int kRim = 10;
      const float aLo = -std::asin(0.3f / 0.7f), aHi = 3.14159265f - aLo;
      for (int k = 0; k <= kRim; k++) {
        float a0 = aLo + (aHi - aLo) * float(k) / kRim, a1 = aLo + (aHi - aLo) * float(k + 1) / kRim;
        if (k == kRim) a0 = aHi, a1 = aLo;  // (the chord along the water)
        auto rim = [&](float a) {
          return Vector3{c.x + side.x * r * std::cos(a), std::max(c.y, mid.y + h * 0.7f * std::sin(a)), c.z + side.z * r * std::cos(a)};
        };
        Vector3 p1 = rim(a0), p2 = rim(a1);
        waterSoup_.tri(mid, p1, p2, water);
        const size_t n = waterSoup_.pos.size();
        auto g = [&](const Vector3& p) { return uint8_t(255 * std::clamp((p.y - c.y) / 3.0f, 0.0f, 1.0f)); };
        waterSoup_.col[n - 3] = Color{uint8_t(255 * most), g(mid), uint8_t(f * 80), 255};
        waterSoup_.col[n - 2] = Color{0, g(p1), uint8_t(f * 80), 255};
        waterSoup_.col[n - 1] = Color{0, g(p2), uint8_t(f * 80), 255};
        auto along = [&](const Vector3& p) { return (p.x - c.x) * side.x + (p.z - c.z) * side.z; };
        waterSoup_.uv.resize(n - 3, Vector2{0, 0});
        waterSoup_.uv.push_back({50.0f, along(mid)});
        waterSoup_.uv.push_back({50.0f, along(p1)});
        waterSoup_.uv.push_back({50.0f, along(p2)});
      }
    }
  };
  splash(foot, 2.0f, 2.2f, 1.0f);
  for (const Vector3& l : lips) splash(l, 1.1f, 1.2f, 0.6f);
  // Spray: three upright fans crossed at 60 degrees round each landing,
  // thick in the middle (the vertex colour's red: 1) and nothing at the
  // rim (0). Marked for water_ps by a flow of 60 m/s, which no water has.
  auto spray = [&](Vector3 c, float r, float h, float most) {
    for (int f = 0; f < 3; f++) {
      float ang = float(f) * 1.0472f;
      Vector3 side{std::cos(ang), 0, std::sin(ang)};
      Vector3 mid{c.x, c.y + h * 0.35f, c.z};
      // (Above the water only, as the splash.)
      constexpr int kRim = 10;
      const float aLo = -std::asin(0.35f / 0.65f), aHi = 3.14159265f - aLo;
      for (int k = 0; k <= kRim; k++) {
        float a0 = aLo + (aHi - aLo) * float(k) / kRim, a1 = aLo + (aHi - aLo) * float(k + 1) / kRim;
        if (k == kRim) a0 = aHi, a1 = aLo;
        auto rim = [&](float a) {
          return Vector3{c.x + side.x * r * std::cos(a), std::max(c.y, mid.y + h * 0.65f * std::sin(a)), c.z + side.z * r * std::cos(a)};
        };
        Vector3 p1 = rim(a0), p2 = rim(a1);
        waterSoup_.tri(mid, p1, p2, Color{uint8_t(255 * most), 255, 255, 255});
        const size_t n = waterSoup_.pos.size();
        waterSoup_.col[n - 2] = waterSoup_.col[n - 1] = Color{0, 0, 0, 255};
        waterSoup_.uv.resize(n - 3, Vector2{0, 0});
        waterSoup_.uv.insert(waterSoup_.uv.end(), 3, Vector2{60.0f, 0.0f});
      }
    }
  };
  // (Thinner where a short curtain lands than at the foot.)
  for (const Vector3& l : lips) spray(l, 1.8f, 1.8f, 0.7f);
  spray(foot, 3.2f, 3.4f, 1.0f);
}

void Terrain::addSteam(Vector3 base, float r, float h, Vector3 lean) {
  constexpr int kRows = 10;
  // Billows about the size of the mouth, a few times bigger up top (in
  // the shader's terms: one noise cell per `size` metres).
  const float size = std::max(0.5f, r * 0.9f);
  for (int f = 0; f < 3; f++) {
    const float ang = float(f) * 1.0472f;
    const Vector3 side{std::cos(ang), 0, std::sin(ang)};
    for (int j = 0; j < kRows; j++) {
      // Five points across each row (edge, shoulder, middle, shoulder,
      // edge) so the column is full across its middle and only feathers at
      // its sides; a single middle point made a thin wisp.
      constexpr float kAcross[5] = {-1.0f, -0.55f, 0.0f, 0.55f, 1.0f}, kFull[5] = {0.0f, 0.85f, 1.0f, 0.85f, 0.0f};
      auto row = [&](int k, Vector3* pts, float* thick) {
        const float t = float(k) / kRows;
        // Wide quickly once it leaves the mouth, then slowly; drifting more
        // the higher it goes.
        const float w = r * (1.0f + 5.0f * std::sqrt(t) + 2.5f * t);
        const Vector3 m{base.x + lean.x * t * t, base.y + h * t, base.z + lean.z * t * t};
        for (int a = 0; a < 5; a++) pts[a] = Vector3Add(m, Vector3Scale(side, w * kAcross[a]));
        // Thick just above the mouth, thinning out to nothing at the top.
        *thick = smoothstep(0.0f, 0.06f, t) * std::pow(1 - t, 1.1f) * (k == 0 ? 0.0f : 1.0f);
      };
      Vector3 p0[5], p1[5];
      float k0, k1;
      row(j, p0, &k0);
      row(j + 1, p1, &k1);
      auto col = [](float k) { return Color{uint8_t(255 * std::clamp(k, 0.0f, 1.0f)), 255, 255, 255}; };
      for (int a = 0; a < 4; a++) {
        const Vector3 tris[2][3] = {{p0[a], p0[a + 1], p1[a + 1]}, {p0[a], p1[a + 1], p1[a]}};
        const Color cols[2][3] = {{col(k0 * kFull[a]), col(k0 * kFull[a + 1]), col(k1 * kFull[a + 1])},
                                  {col(k0 * kFull[a]), col(k1 * kFull[a + 1]), col(k1 * kFull[a])}};
        for (int q = 0; q < 2; q++) {
          waterSoup_.tri(tris[q][0], tris[q][1], tris[q][2], Color{255, 255, 255, 255});
          const size_t n = waterSoup_.pos.size();
          for (int v = 0; v < 3; v++) waterSoup_.col[n - 3 + size_t(v)] = cols[q][v];
          waterSoup_.uv.resize(n - 3, Vector2{0, 0});
          waterSoup_.uv.insert(waterSoup_.uv.end(), 3, Vector2{60.0f, size});
        }
      }
    }
  }
}

// A channel's ground across it, `a` metres from its middle: the bed
// under the water (rounded up to the waterline at H), then the bank, cut
// steep at the water and rounding over at the top, to the land (S) a
// metre past it. Where the land is lower than the bank should be (a
// cross-slope's downhill side) a low bank holds the water in.
static float channelProfile(float a, float H, float W, float Bk, float wd, float cut, float S) {
  const float bed = W - wd, edge = W + 0.03f;
  if (a < H) return bed + (edge - bed) * smoothstep(0.45f, 1.0f, a / std::max(H, 0.01f));
  const float top = cut > 0 ? std::max(S, W + std::min(0.3f, cut)) : std::max(S, edge);
  if (a < H + Bk) return edge + (top - edge) * std::sin(1.5707963f * (a - H) / std::max(Bk, 0.01f));
  if (a < H + Bk + 1) return top + (S - top) * smoothstep(0.0f, 1.0f, a - H - Bk);
  return S;
}

float Terrain::carved(float x, float z, float S, float* near, float* waterY, float* outer, float* fromEdge, float* bankWidth) const {
  if (near) *near = 0;
  if (fromEdge) *fromEdge = FLT_MAX;
  if (waterY) *waterY = -FLT_MAX;
  if (outer) *outer = 1;
  if (cutA_.empty()) return S;
  const int cx = int(std::floor((x - minX) / cell_)), cz = int(std::floor((z - minZ) / cell_));
  if (cx < 0 || cz < 0 || cx >= nx_ || cz >= nz_) return S;
  const size_t k = size_t(cz) * size_t(nx_) + size_t(cx);
  float y = S;
  bool have = false;
  for (int32_t ref : {cutA_[k], cutB_[k]}) {
    if (ref < 0) continue;
    const Cut& c = cuts_[size_t(ref >> 20)];
    const int i0 = ref & 0xFFFFF, n = int(c.p.size());
    // The nearest point of its middle line (within a few points of the
    // cell's nearest), and the channel's shape there.
    float best = FLT_MAX, bt = 0;
    int bi = std::min(i0, n - 1);
    if (n == 1) best = (x - c.p[0].x) * (x - c.p[0].x) + (z - c.p[0].z) * (z - c.p[0].z);
    for (int i = std::max(0, i0 - 14); i < std::min(n - 1, i0 + 14); i++) {
      const Vector3 &p = c.p[size_t(i)], &q = c.p[size_t(i) + 1];
      const float ex = q.x - p.x, ez = q.z - p.z, len2 = ex * ex + ez * ez;
      const float t = len2 > 0 ? std::clamp(((x - p.x) * ex + (z - p.z) * ez) / len2, 0.0f, 1.0f) : 0.0f;
      const float dx = p.x + ex * t - x, dz = p.z + ez * t - z, d2 = dx * dx + dz * dz;
      if (d2 < best) best = d2, bi = i, bt = t;
    }
    const size_t i = size_t(bi), j = std::min(i + 1, c.p.size() - 1);
    auto at = [&](const std::vector<float>& v) { return v[i] + (v[j] - v[i]) * bt; };
    // (Which bank: left or right of the line, looking downstream.)
    const Vector3 &pi = c.p[i], &pj = c.p[j];
    const bool right = (pj.x - pi.x) * (z - pi.z) - (pj.z - pi.z) * (x - pi.x) < 0;
    const float a = std::sqrt(best), H = at(c.H), Bk = at(right ? c.Bk : c.BkL), W = c.p[i].y + (c.p[j].y - c.p[i].y) * bt;
    const float pr = channelProfile(a, H, W, Bk, at(c.wd), at(c.cut), S);
    // (Past its banks it's the land's own height, S, which where another
    // channel runs may be far under that one's bed: the grid is sunk there.)
    if (a < H + Bk + 1) y = have ? std::min(y, pr) : pr, have = true;
    const float nr = a < H ? 1 + (1 - a / std::max(H, 0.01f)) : 1 - smoothstep(H, H + Bk + 0.6f, a);
    if (near && nr > *near) *near = nr;
    if (waterY && a < H + Bk + 1.5f) *waterY = std::max(*waterY, W);
    if (fromEdge && a < H + Bk + 1.5f && a - H < *fromEdge) {
      *fromEdge = a - H;
      if (bankWidth) *bankWidth = Bk;
    }
    if (outer) *outer = std::min(*outer, smoothstep(H + Bk + 1, H + Bk + 1 + 3.3f * cell_, a));
  }
  return y;
}

bool Terrain::waterEdge(float x, float z, float* fromEdge, float* bankWidth, float* waterY) const {
  float e = FLT_MAX, bk = 0, wy = -FLT_MAX;
  carved(x, z, 0, nullptr, &wy, nullptr, &e, &bk);
  if (e == FLT_MAX) return false;
  if (fromEdge) *fromEdge = e;
  if (bankWidth) *bankWidth = bk;
  if (waterY) *waterY = wy;
  return true;
}

float Terrain::channelAt(float x, float z, float* waterY) const {
  float near = 0;
  carved(x, z, 0, &near, waterY);
  return std::min(near, 1.0f);
}

void Terrain::addChannel(const ChannelSpec& spec) {
  const size_t n0 = spec.line.size();
  if (n0 < 2 || spec.half.size() != n0) return;
  auto param = [&](const std::vector<float>& v, size_t i, float def) { return v.size() == n0 ? v[i] : def; };
  // Its middle, smoothed (no kinks for the skin to fold over).
  std::vector<Vector3> p = spec.line;
  for (int pass = 0; pass < 6; pass++) {
    std::vector<Vector3> q = p;
    for (size_t i = 1; i + 1 < p.size(); i++) {
      q[i].x = 0.25f * p[i - 1].x + 0.5f * p[i].x + 0.25f * p[i + 1].x;
      q[i].z = 0.25f * p[i - 1].z + 0.5f * p[i].z + 0.25f * p[i + 1].z;
    }
    p.swap(q);
  }
  auto acrossAt = [&](size_t i) {
    const Vector3 a = p[i ? i - 1 : 0], b = p[std::min(i + 1, p.size() - 1)];
    Vector3 d = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
    return Vector3{-d.z, 0, d.x};
  };
  // The water's level: under the lowest ground across it by its cut, one
  // level through a pool, and never rising on the way down.
  Cut c;
  std::vector<int> group;
  std::vector<float> flow;
  float lastW = FLT_MAX;
  std::vector<float> W(n0);
  for (size_t i = 0; i < n0; i++) {
    const float H = spec.half[i];
    const Vector3 ac = acrossAt(i);
    float g = FLT_MAX;
    for (float o : {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f}) g = std::min(g, surfaceOn(h_, p[i].x + ac.x * o * H, p[i].z + ac.z * o * H));
    W[i] = spec.level.size() == n0 ? spec.level[i] : g - param(spec.cut, i, 0.45f);
  }
  for (size_t i = 0; i < n0; i++) {
    const int gi = spec.group.size() == n0 ? spec.group[i] : 0;
    if (gi <= 0) continue;
    float m = FLT_MAX;
    for (size_t j = 0; j < n0; j++)
      if (spec.group.size() == n0 && spec.group[j] == gi) m = std::min(m, W[j]);
    W[i] = m;
  }
  // (A stream that comes to a new river ends there, at its level.)
  float joins = -FLT_MAX;
  auto riverHere = [&](float x, float z) {
    if (spec.river || riverAt(x, z) < 0.6f) return false;
    for (const Channel& ch : chans_) {
      if (!ch.river) continue;
      float best = FLT_MAX;
      size_t bi = 0;
      for (size_t i = 0; i < ch.pts.size(); i++)
        if (const float d = std::hypot(ch.pts[i].x - x, ch.pts[i].z - z); d < best) best = d, bi = i;
      if (best < ch.half[bi] + 0.2f) {
        joins = ch.pts[bi].y;
        return true;
      }
    }
    return false;
  };
  const float reach0 = 2.0f;
  for (size_t i = 0; i < n0; i++) {
    if (!inside(p[i].x, p[i].z, reach0)) break;
    float w = std::min(W[i], lastW);
    bool last = false;
    if (spec.lake && w < waterY + 0.05f) w = waterY + 0.02f, last = true;  // (into a lake or the sea)
    if (riverHere(p[i].x, p[i].z)) last = true;
    lastW = w;
    c.p.push_back({p[i].x, w, p[i].z});
    c.H.push_back(spec.half[i]);
    c.Bk.push_back(param(spec.bank, i, 0.8f));
    c.wd.push_back(param(spec.depth, i, 0.3f));
    c.cut.push_back(param(spec.cut, i, 0.45f));
    group.push_back(spec.group.size() == n0 ? spec.group[i] : 0);
    flow.push_back(param(spec.flow, i, 0.0f));
    if (last) break;
  }
  for (Vector3& q : c.p) q.y = std::max(q.y, joins);
  const size_t n = c.p.size();
  if (n < 2) return;
  const int id = int(cuts_.size());
  // Nothing in a stream is regular: it widens and narrows, its banks are
  // high and steep in one place and low and slumped in the next, one side
  // unlike the other. (Not through a pool, or across a ford.)
  {
    float along = 0;
    const uint32_t sd = uint32_t(id) * 7919u + 17u;
    c.BkL = c.Bk;
    for (size_t i = 0; i < n; i++) {
      if (i) along += std::hypot(c.p[i].x - c.p[i - 1].x, c.p[i].z - c.p[i - 1].z);
      if (group[i] > 0 || c.cut[i] <= 0.05f) continue;
      auto nz = [&](float scale, uint32_t k) { return 0.5f + 0.5f * std::clamp(fbm(along * scale, float(k) * 3.7f, sd + k, 2) * 1.6f, -1.0f, 1.0f); };
      c.H[i] *= spec.river ? 0.82f + 0.36f * nz(0.05f, 1) : 0.55f + 0.9f * nz(0.13f, 1);
      c.Bk[i] *= 0.7f + 1.5f * nz(0.22f, 2);  // (mostly lying back: a step cut all along reads as a ditch)
      c.BkL[i] *= 0.7f + 1.5f * nz(0.22f, 3);
      if (spec.river) continue;  // (its level is given)
      const float k = 0.5f + 0.8f * nz(0.12f, 4);
      // (A higher bank is the water lying lower in it.)
      const float more = c.cut[i] * (k - 1);
      c.cut[i] += more;
      c.p[i].y -= more;
    }
    for (size_t i = 1; i < n; i++)
      if (group[i] == 0 || group[i] != group[i - 1]) c.p[i].y = std::min(c.p[i].y, c.p[i - 1].y);  // (still never rising)
    for (Vector3& q : c.p) q.y = std::max(q.y, joins);
  }
  cuts_.push_back(c);
  const Cut& cut = cuts_.back();

  // Which grid cells it is near: as far as its skin reaches (see below).
  if (cutA_.empty()) cutA_.assign(size_t(nx_) * size_t(nz_), -1), cutB_.assign(cutA_.size(), -1);
  float maxReach = 0;
  for (size_t i = 0; i < n; i++) maxReach = std::max(maxReach, cut.H[i] + std::max(cut.Bk[i], cut.BkL[i]) + 1 + 3.3f * cell_);
  std::unordered_map<size_t, float> mine;  // this channel's cells, by how near their middles are
  for (size_t i = 0; i < n; i++) {
    const float R = cut.H[i] + std::max(cut.Bk[i], cut.BkL[i]) + 1 + 3.3f * cell_ + 0.8f * cell_;
    const int x0 = std::max(0, int(std::floor((cut.p[i].x - R - minX) / cell_))), x1 = std::min(nx_ - 1, int(std::floor((cut.p[i].x + R - minX) / cell_)));
    const int z0 = std::max(0, int(std::floor((cut.p[i].z - R - minZ) / cell_))), z1 = std::min(nz_ - 1, int(std::floor((cut.p[i].z + R - minZ) / cell_)));
    for (int z = z0; z <= z1; z++)
      for (int x = x0; x <= x1; x++) {
        const float dx = minX + (float(x) + 0.5f) * cell_ - cut.p[i].x, dz = minZ + (float(z) + 0.5f) * cell_ - cut.p[i].z;
        const float d = std::hypot(dx, dz);
        if (d > R) continue;
        const size_t k = size_t(z) * size_t(nx_) + size_t(x);
        auto it = mine.find(k);
        if (it != mine.end() && it->second <= d) continue;
        mine[k] = d;
        const int32_t ref = int32_t(id) << 20 | int32_t(i);
        if (cutA_[k] < 0 || (cutA_[k] >> 20) == id) cutA_[k] = ref;
        else if (cutB_[k] < 0 || (cutB_[k] >> 20) == id) cutB_[k] = ref;
      }
  }

  // Sink the grid out of sight under it: every vertex of a triangle that
  // reaches into the channel goes to half a metre under its bed (all but
  // those under the road's own surface, which the road needs).
  std::vector<size_t> sunk;
  for (const auto& kv : mine) {
    const size_t k = kv.first;
    const float vx = vx_[k], vz = vz_[k];
    if (d_[k] < halfW_ + 0.6f && !form.bridgeAt(s_[k], 2) && !spec.ford) continue;
    // Nearest point of the line.
    float best = FLT_MAX;
    size_t bi = 0;
    for (size_t i = 0; i < n; i++) {
      float d2 = (cut.p[i].x - vx) * (cut.p[i].x - vx) + (cut.p[i].z - vz) * (cut.p[i].z - vz);
      if (d2 < best) best = d2, bi = i;
    }
    const float a = std::sqrt(best);
    if (a > cut.H[bi] + std::max(cut.Bk[bi], cut.BkL[bi]) + 1 + 1.7f * cell_) continue;
    const float bed = cut.p[bi].y - cut.wd[bi];
    const float to = std::min(h_[k], bed) - 0.5f;
    if (to < hc_[k]) hc_[k] = to, sunk.push_back(k);
  }
  // (The vertices themselves, in the land's triangles: found by where they are.)
  if (!sunk.empty()) {
    std::unordered_map<uint64_t, float> drop;
    auto key = [](float x, float z) {
      uint32_t a, b;
      std::memcpy(&a, &x, 4), std::memcpy(&b, &z, 4);
      return uint64_t(a) << 32 | b;
    };
    for (size_t k : sunk) drop[key(vx_[k], vz_[k])] = hc_[k];
    for (Soup* sp : soup_.soups())
      for (Vector3& v : sp->pos) {
        auto it = drop.find(key(v.x, v.z));
        if (it != drop.end()) v.y = it->second;
      }
  }

  // The skin: rows across the channel, a row about every metre along it
  // and on past each end until the sunk land is covered; finely spaced
  // over the water and banks, then out to where the land is its own again.
  struct Row {
    Vector3 c, across;
    float H, Bk;
  };
  std::vector<Row> rows;
  const float step = 1.25f;
  {
    std::vector<Row> line;
    for (size_t i = 0; i < n; i++) line.push_back({cut.p[i], acrossAt(i), cut.H[i], std::max(cut.Bk[i], cut.BkL[i])});
    // (Out past the ends, straight on.)
    auto ext = [&](const Row& e, Vector3 out, bool front) {
      std::vector<Row> more;
      for (float d = step; d < maxReach + step; d += step * 1.5f) {
        Row r = e;
        r.c = Vector3Add(e.c, Vector3Scale(out, d));
        more.push_back(r);
      }
      if (front) std::reverse(more.begin(), more.end());
      return more;
    };
    Vector3 d0 = Vector3Normalize({p[0].x - p[1].x, 0, p[0].z - p[1].z});
    Vector3 d1 = Vector3Normalize({cut.p[n - 1].x - cut.p[n - 2].x, 0, cut.p[n - 1].z - cut.p[n - 2].z});
    rows = ext(line.front(), d0, true);
    // (Resampled about a metre apart.)
    float since = step;
    for (size_t i = 0; i < n; i++) {
      if (i > 0) since += std::hypot(cut.p[i].x - cut.p[i - 1].x, cut.p[i].z - cut.p[i - 1].z);
      if (since >= step * 0.999f || i + 1 == n) rows.push_back(line[i]), since = 0;
    }
    for (const Row& r : ext(line.back(), d1, false)) rows.push_back(r);
  }
  // Offsets across, the same count in every row.
  auto offsets = [&](const Row& r) {
    const float H = std::max(r.H, 0.05f), B = r.Bk, in = H + B + 1, E = in + 3.3f * cell_;
    std::vector<float> o = {0, 0.4f * H, 0.75f * H, H, H + 0.25f * B, H + 0.55f * B, H + B, H + B + 0.5f, in};
    const int outerN = 3;
    for (int k = 1; k <= outerN; k++) o.push_back(in + (E - in) * float(k) / outerN);
    std::vector<float> all;
    for (size_t k = o.size(); k-- > 1;) all.push_back(-o[k]);
    for (float v : o) all.push_back(v);
    return all;
  };
  const size_t cols = offsets(rows.front()).size();
  std::vector<Vector3> P(rows.size() * cols);
  std::vector<float> nearV(P.size()), wY(P.size()), outV(P.size());
  for (size_t r = 0; r < rows.size(); r++) {
    const std::vector<float> o = offsets(rows[r]);
    for (size_t j = 0; j < cols; j++) {
      Vector3 v = Vector3Add(rows[r].c, Vector3Scale(rows[r].across, o[j]));
      v.y = surfaceAt(v.x, v.z);
      float near = 0, wy = -FLT_MAX, out = 1;
      carved(v.x, v.z, v.y, &near, &wy, &out);
      P[r * cols + j] = v, nearV[r * cols + j] = near, wY[r * cols + j] = wy, outV[r * cols + j] = out;
    }
  }
  auto Pat = [&](long r, long j) {
    r = std::clamp(r, 0L, long(rows.size()) - 1), j = std::clamp(j, 0L, long(cols) - 1);
    return P[size_t(r) * cols + size_t(j)];
  };
  const Color earth = hex(0x4b3f30), stones = hex(0x77705f), wetRock = hex(0x3c3a35);
  for (size_t r = 0; r + 1 < rows.size(); r++) {
    // (A row joined to the next only where they are near each other: not
    // across the gap where the line was resampled past a bend.)
    for (size_t j = 0; j + 1 < cols; j++) {
      const size_t q[4] = {r * cols + j, (r + 1) * cols + j, (r + 1) * cols + j + 1, r * cols + j + 1};
      for (int t = 0; t < 2; t++) {
        const size_t tri[3] = {q[0], t == 0 ? q[1] : q[2], t == 0 ? q[2] : q[3]};
        Vector3 a = P[tri[0]], b = P[tri[1]], cc = P[tri[2]];
        Vector3 f = Vector3CrossProduct(Vector3Subtract(b, a), Vector3Subtract(cc, a));
        // (Folded over on the inside of a bend: the rows either side cover it.)
        if (f.y >= 0) continue;
        // (Wholly out on the land, which is its own there: the corners past the ends.)
        if (outV[tri[0]] >= 1 && outV[tri[1]] >= 1 && outV[tri[2]] >= 1) continue;
        Vector3 ks[3] = {a, b, cc};
        Color kc[3];
        uint8_t km[3];
        Vector3 kn[3];
        Vector2 ku[3];
        for (int v = 0; v < 3; v++) {
          const size_t idx = tri[v];
          const long rr = long(idx / cols), jj = long(idx % cols);
          Vector3 dl = Vector3Subtract(Pat(rr, jj + 1), Pat(rr, jj - 1)), ds = Vector3Subtract(Pat(rr + 1, jj), Pat(rr - 1, jj));
          Vector3 nn = Vector3Normalize(Vector3CrossProduct(dl, ds));
          if (nn.y < 0) nn = Vector3Negate(nn);
          kn[v] = nn;
          const Vector3 pv = ks[v];
          // The land's own colour here (as its vertices were coloured).
          const float fx = std::clamp((pv.x - minX) / cell_, 0.0f, float(nx_ - 1) - 0.001f);
          const float fz = std::clamp((pv.z - minZ) / cell_, 0.0f, float(nz_ - 1) - 0.001f);
          const int ix = int(fx), iz = int(fz);
          const float tx = fx - float(ix), tz = fz - float(iz);
          auto vcAt = [&](int x, int z) { return vc_[size_t(z) * size_t(nx_) + size_t(x)]; };
          Color land = mix(mix(vcAt(ix, iz), vcAt(ix + 1, iz), tx), mix(vcAt(ix, iz + 1), vcAt(ix + 1, iz + 1), tx), tz);
          uint8_t lm = vm_[size_t(std::lround(fz)) * size_t(nx_) + size_t(std::lround(fx))];
          const float near = nearV[idx];
          Color col = land;
          uint8_t m = lm;
          if (near > 1) {
            col = mix(earth, stones, smoothstep(1.0f, 1.35f, near));  // the bed: stones and gravel
            m = mat(Material::Ground);
          } else if (near > 0) {
            // The banks: the grass comes over the top and down any bank
            // that lies back; bare earth where it's cut steep, and a band
            // of mud at the water.
            // (In patches, not a band traced along it: the grass reaches
            // the water in places, bare earth slumps in others.)
            const float patch = 0.5f + 0.5f * noise2(pv.x * 0.45f, pv.z * 0.45f, 0x5EEDu) + 0.25f * noise2(pv.x * 1.7f, pv.z * 1.7f, 0x5EEEu);
            const float bare = (smoothstep(0.2f, 0.7f, near) * smoothstep(0.93f, 0.72f, nn.y) + 0.6f * smoothstep(0.85f, 1.0f, near)) * smoothstep(0.35f, 0.65f, patch);
            col = mix(land, earth, std::min(bare, 1.0f));
            if (bare > 0.45f) m = mat(Material::Dirt);
            // At the water's edge, in places, a bar of gravel and cobbles
            // washed up out of the bed (more on the low side).
            const float bar = smoothstep(0.7f, 0.9f, near) * smoothstep(0.45f, 0.7f, 1.0f - patch + 0.3f * (nn.y - 0.8f));
            if (bar > 0.05f) {
              col = mix(col, mix(stones, land, 0.25f), bar);
              if (bar > 0.5f) m = mat(Material::Ground);
            }
          }
          if (near > 0.2f && nn.y < 0.45f) col = mix(col, wetRock, 0.55f), m = mat(Material::Rock);  // a cliff of a bank is rock
          kc[v] = col, km[v] = m ? m : uint8_t(1);
          float above = wY[idx] > -FLT_MAX ? pv.y - wY[idx] : pv.y - waterY;
          ku[v] = {2 + std::clamp(above * 2.5f, -1.5f, 8.0f), 0};  // (a stream's wet band is narrower than a lake's)
        }
        // (Flat shading: one colour a triangle, as the land's.)
        if (!smooth) {
          const Color m3 = {uint8_t((kc[0].r + kc[1].r + kc[2].r) / 3), uint8_t((kc[0].g + kc[1].g + kc[2].g) / 3),
                            uint8_t((kc[0].b + kc[1].b + kc[2].b) / 3), 255};
          kc[0] = kc[1] = kc[2] = m3;
        }
        Vector3 mid = Vector3Scale(Vector3Add(Vector3Add(a, b), cc), 1.0f / 3);
        Soup& sp = soup_.at(mid);
        // (Wound as the land's are: facing up.)
        std::swap(ks[1], ks[2]), std::swap(kc[1], kc[2]), std::swap(km[1], km[2]), std::swap(kn[1], kn[2]), std::swap(ku[1], ku[2]);
        sp.tri(ks[0], ks[1], ks[2], kc, km);
        const size_t base = sp.pos.size() - 3;
        sp.uv.resize(sp.pos.size());
        for (int v = 0; v < 3; v++) sp.uv[base + v] = ku[v];
        if (smooth) {
          sp.nrm.resize(sp.pos.size());
          for (int v = 0; v < 3; v++) sp.nrm[base + v] = kn[v];
        }
      }
    }
  }

  // The water: level across, from bank to bank, running downhill. The
  // current at each point, the way the line runs there and as fast as it
  // drops, shared by the pieces either side (so it turns smoothly round a
  // bend, not in steps the foam would show).
  std::vector<Vector2> cur(n, Vector2{0, 0});
  for (size_t i = 1; i < n; i++) {
    const Vector3 c0 = cut.p[i - 1], c1 = cut.p[i];
    Vector3 dir = Vector3Normalize({c1.x - c0.x, 0, c1.z - c0.z});
    const float run = std::max(0.3f, std::hypot(c1.x - c0.x, c1.z - c0.z));
    float speed = flow[i] > 0 ? flow[i] : std::clamp(0.7f + 18 * std::max(0.0f, c0.y - c1.y) / run, 0.5f, 3.0f);
    const Vector2 f{dir.x * speed, dir.z * speed};
    cur[i - 1] = {cur[i - 1].x + f.x, cur[i - 1].y + f.y};
    cur[i] = {cur[i].x + f.x, cur[i].y + f.y};
  }
  for (size_t i = 1; i + 1 < n; i++) cur[i] = {cur[i].x * 0.5f, cur[i].y * 0.5f};
  for (size_t i = 1; i < n; i++) {
    const Vector3 a0 = acrossAt(i - 1), a1 = acrossAt(i);
    const float h0 = cut.H[i - 1] + 0.1f, h1 = cut.H[i] + 0.1f;
    if (cut.H[i - 1] < 0.04f && cut.H[i] < 0.04f) continue;
    const Vector3 c0 = cut.p[i - 1], c1 = cut.p[i];
    Vector3 l0 = Vector3Subtract(c0, Vector3Scale(a0, h0)), r0 = Vector3Add(c0, Vector3Scale(a0, h0));
    Vector3 l1 = Vector3Subtract(c1, Vector3Scale(a1, h1)), r1 = Vector3Add(c1, Vector3Scale(a1, h1));
    Vector3 dir = Vector3Normalize({c1.x - c0.x, 0, c1.z - c0.z});
    const float run = std::max(0.3f, std::hypot(c1.x - c0.x, c1.z - c0.z));
    float speed = flow[i] > 0 ? flow[i] : std::clamp(0.7f + 18 * std::max(0.0f, c0.y - c1.y) / run, 0.5f, 3.0f);
    (void)dir, (void)speed;
    waterSoup_.quad(l0, l1, r1, r0, spec.water);
    waterSoup_.uv.resize(waterSoup_.pos.size() - 6, Vector2{0, 0});
    for (const Vector2& f : {cur[i - 1], cur[i], cur[i], cur[i - 1], cur[i], cur[i - 1]}) waterSoup_.uv.push_back(f);
    // (Marked, by a normal that points down, as a channel's: water_ps leaves it out where stream_sim.h's stands in for it.)
    waterSoup_.nrm.resize(waterSoup_.pos.size() - 6, Vector3{0, 0, 0});
    waterSoup_.nrm.insert(waterSoup_.nrm.end(), 6, Vector3{0, spec.river ? -2.0f : -1.0f, 0});
  }
  Channel ch;
  ch.pts = cut.p, ch.half = cut.H, ch.bank = cut.Bk, ch.group = group;
  ch.river = spec.river;
  if (spec.rapid.size() == n0) ch.rapid.assign(spec.rapid.begin(), spec.rapid.begin() + long(n));
  chans_.push_back(std::move(ch));
}

bool Terrain::gullyLine(size_t bi, uint32_t seed, bool uncut, std::vector<GullyPt>* line, size_t* mid) const {
  const Bridge& b = form.bridges[bi];
  const Vector3 across{-b.dir.z, 0, b.dir.x};
  // A stream doesn't run straight: it wanders from side to side of its
  // gully's floor (straight under the bridge, which it was built across).
  const float amp = std::min(1.6f, 0.4f * b.bed);
  const float ph1 = hash01(int(bi), 3, seed + 71) * 6.28f, ph2 = hash01(int(bi), 4, seed + 71) * 6.28f;
  const float L1 = 38 + 16 * hash01(int(bi), 5, seed + 71), L2 = 22 + 6 * hash01(int(bi), 6, seed + 71);
  const float Hg = std::clamp(0.3f * b.bed, 0.7f, 1.3f);
  line->clear();
  *mid = 0;
  for (float a = -b.up; a <= b.down; a += 1.0f) {
    const float wob = amp * smoothstep(6.0f, 22.0f, std::fabs(a)) *
                      (0.8f * std::sin(a * 6.2832f / L1 + ph1) + 0.2f * std::sin(a * 6.2832f / L2 + ph2));
    Vector3 p = Vector3Add(Vector3Add(b.centre, Vector3Scale(b.dir, a)), Vector3Scale(across, wob));
    if (b.presence(a) < 0.3f || !inside(p.x, p.z, 4)) {
      if (a < 0) {
        line->clear();
        continue;
      }
      break;  // (only the stretch the bridge is on)
    }
    const float H = Hg * smoothstep(0.3f, 0.75f, b.presence(a));
    // The lowest ground across the water, as the channel will find it.
    float g = FLT_MAX;
    for (float o : {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f}) {
      const float x = p.x + across.x * o * H, z = p.z + across.z * o * H;
      g = std::min(g, surfaceOn(h_, x, z) - (uncut ? b.cut(x, z) : 0.0f));
    }
    if (a <= 0) *mid = line->size();
    line->push_back({p, H, g});
  }
  return line->size() >= 9 && *mid > 0 && *mid + 1 < line->size();
}

void Terrain::gullyStreams(const Biome& B, uint32_t seed) {
  std::vector<GullyPt> line;
  for (size_t bi = 0; bi < form.bridges.size(); bi++) {
    size_t mid = 0, from = 0;
    bool down = true, outflow = false;
    if (!gullyLine(bi, seed, false, &line, &mid) || !gullyCourse(line, mid, waterY, &down, &from, &outflow)) continue;
    ChannelSpec spec;
    spec.water = B.waterTop;
    for (long i = long(from); i >= 0 && i < long(line.size()); i += down ? 1 : -1) {
      spec.line.push_back(line[size_t(i)].p);
      spec.half.push_back(line[size_t(i)].half);
      // (An outflow leaves its lake at the lake's level, never over it.)
      const float fl = line[size_t(i)].floor, c = gullyCutAt(fl, waterY);
      spec.cut.push_back(outflow && i == long(from) ? std::max(c, fl - waterY - 0.15f) : c);
      spec.depth.push_back(0.35f);
      spec.bank.push_back(1.0f);
    }
    addChannel(spec);
  }
}

void Terrain::upload() {
  UploadQueue q;
  queueUpload(q);
  q.run(0);
}

void Terrain::queueUpload(UploadQueue& q) {
  soup_.queueUpload(tiles, q);
  skirt_.queueUpload(skirt, q);
  waterSoup_.queueUpload(water, q);
}

size_t Terrain::vertexCount() const { return soup_.vertexCount() + skirt_.vertexCount() + waterSoup_.pos.size(); }
size_t Terrain::skirtVertexCount() const { return skirt_.vertexCount(); }

void Terrain::unload() {
  unloadTiles(tiles);
  unloadTiles(skirt);
  UnloadMesh(water);
  water = Mesh{};
}

float Terrain::sample(const std::vector<float>& v, float x, float z) const {
  float fx = std::clamp((x - minX) / cell_, 0.0f, float(nx_ - 1) - 0.001f);
  float fz = std::clamp((z - minZ) / cell_, 0.0f, float(nz_ - 1) - 0.001f);
  int ix = int(fx), iz = int(fz);
  float tx = fx - ix, tz = fz - iz;
  auto at = [&](int a, int b) { return v[size_t(b) * size_t(nx_) + size_t(a)]; };
  float a = at(ix, iz) + (at(ix + 1, iz) - at(ix, iz)) * tx;
  float b = at(ix, iz + 1) + (at(ix + 1, iz + 1) - at(ix, iz + 1)) * tx;
  return a + (b - a) * tz;
}

float Terrain::heightAt(float x, float z) const {
  const float y = sample(h_, x, z);
  return cuts_.empty() ? y : carved(x, z, y);
}

float Terrain::surfaceOn(const std::vector<float>& hv, float x, float z) const {
  if (vx_.empty()) return sample(hv, x, z);  // (still building: the grid's guess)
  // The drawn land: find the triangle over (x, z). The vertices move at
  // most a quarter of a cell or so, so it is in this cell or a neighbour.
  const float fx = (x - minX) / cell_, fz = (z - minZ) / cell_;
  const int cx = int(std::floor(fx)), cz = int(std::floor(fz));
  auto vtx = [&](int a, int b) {
    size_t k = size_t(b) * size_t(nx_) + size_t(a);
    return Vector3{vx_[k], hv[k], vz_[k]};
  };
  // (x, z) in triangle abc, with its height there; e: how far outside counts as in.
  auto in = [&](Vector3 a, Vector3 b, Vector3 c, float e, float* y) {
    float d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
    if (std::fabs(d) < 1e-9f) return false;
    float l1 = ((b.z - c.z) * (x - c.x) + (c.x - b.x) * (z - c.z)) / d;
    float l2 = ((c.z - a.z) * (x - c.x) + (a.x - c.x) * (z - c.z)) / d;
    float l3 = 1 - l1 - l2;
    if (l1 < -e || l2 < -e || l3 < -e) return false;
    *y = l1 * a.y + l2 * b.y + l3 * c.y;
    return true;
  };
  for (float e : {1e-4f, 0.02f})
    for (int i = 0; i < 9; i++) {
      // The cell itself first, then its neighbours.
      static const int order[9][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
      int ix = cx + order[i][0], iz = cz + order[i][1];
      if (ix < 0 || iz < 0 || ix + 1 >= nx_ || iz + 1 >= nz_) continue;
      Vector3 v00 = vtx(ix, iz), v10 = vtx(ix + 1, iz), v01 = vtx(ix, iz + 1), v11 = vtx(ix + 1, iz + 1);
      float y;
      if (flip_[size_t(iz) * size_t(nx_) + size_t(ix)]) {
        if (in(v00, v01, v11, e, &y) || in(v00, v11, v10, e, &y)) return y;
      } else if (in(v00, v01, v10, e, &y) || in(v10, v01, v11, e, &y)) {
        return y;
      }
    }
  return sample(hv, x, z);  // (off the block)
}

float Terrain::surfaceAt(float x, float z) const { return landAt(x, z) + earthAt(x, z); }

void Terrain::setEarth(TrailEarth e, const Road& road) {
  earth_ = std::move(e);
  earthRoad_ = &road;
  earthNear_.assign(size_t(nx_) * size_t(nz_), 0);
  for (const EarthWork& w : earth_.works) {
    const float reach = std::max(w.reachL, w.reachR) + 0.5f;
    for (float s = w.from; s <= w.to; s += 1) {
      const Vector3 p = road.at(s).pos;
      const int x0 = std::max(0, int((p.x - reach - minX) / cell_)), x1 = std::min(nx_ - 1, int((p.x + reach - minX) / cell_));
      const int z0 = std::max(0, int((p.z - reach - minZ) / cell_)), z1 = std::min(nz_ - 1, int((p.z + reach - minZ) / cell_));
      for (int z = z0; z <= z1; z++)
        for (int x = x0; x <= x1; x++) earthNear_[size_t(z) * size_t(nx_) + size_t(x)] = 1;
    }
  }
}

float Terrain::earthAt(float x, float z) const {
  if (earthNear_.empty()) return 0;
  const int ix = int(std::floor((x - minX) / cell_)), iz = int(std::floor((z - minZ) / cell_));
  if (ix < 0 || iz < 0 || ix >= nx_ || iz >= nz_ || !earthNear_[size_t(iz) * size_t(nx_) + size_t(ix)]) return 0;
  return earth_.at(*earthRoad_, x, z);
}

float Terrain::landAt(float x, float z) const {
  const float y = surfaceOn(h_, x, z);
  if (cuts_.empty()) return y;
  float outer = 1;
  const float c = carved(x, z, y, nullptr, nullptr, &outer);
  if (outer >= 1 && c == y) return y;
  // (On a channel's skin, which lies a few centimetres over the land sunk
  // under it, coming down onto it over its last few metres.)
  return std::max(c, surfaceOn(hc_, x, z) + 0.04f * (1 - outer));
}
float Terrain::crossFall(float s) const {
  if (fall_.empty()) return 0;
  float f = std::clamp(s + lead_, 0.0f, float(fall_.size() - 1));
  size_t i = std::min(size_t(f), fall_.size() - 2);
  return fall_[i] + (fall_[i + 1] - fall_[i]) * (f - float(i));
}
float Terrain::roadDistAt(float x, float z) const { return sample(d_, x, z); }
float Terrain::gullyAt(float x, float z) const { return sample(g_, x, z); }
float Terrain::riverAt(float x, float z) const { return r_.empty() ? 0.0f : sample(r_, x, z); }
float Terrain::riverLandAt(float x, float z) const { return rl_.empty() ? 0.0f : sample(rl_, x, z); }
float Terrain::coastAt(float x, float z) const {
  if (cz_.empty() || !inside(x, z)) return -1;
  // (Nearest vertex, not blended: -1, 0..1 and 2+ are different things.)
  int gx = std::clamp(int(std::lround((x - minX) / cell_)), 0, nx_ - 1);
  int gz = std::clamp(int(std::lround((z - minZ) / cell_)), 0, nz_ - 1);
  return cz_[size_t(gz) * size_t(nx_) + size_t(gx)];
}
bool Terrain::triangleAt(float x, float z, size_t k[3], float l[3]) const {
  if (vx_.empty()) return false;
  const float fx = (x - minX) / cell_, fz = (z - minZ) / cell_;
  const int cx = int(std::floor(fx)), cz = int(std::floor(fz));
  auto in = [&](size_t a, size_t b, size_t c, float e) {
    const float ax = vx_[a], az = vz_[a], bx = vx_[b], bz = vz_[b], ccx = vx_[c], ccz = vz_[c];
    float d = (bz - ccz) * (ax - ccx) + (ccx - bx) * (az - ccz);
    if (std::fabs(d) < 1e-9f) return false;
    float l1 = ((bz - ccz) * (x - ccx) + (ccx - bx) * (z - ccz)) / d;
    float l2 = ((ccz - az) * (x - ccx) + (ax - ccx) * (z - ccz)) / d;
    float l3 = 1 - l1 - l2;
    if (l1 < -e || l2 < -e || l3 < -e) return false;
    k[0] = a, k[1] = b, k[2] = c;
    l[0] = std::max(l1, 0.0f), l[1] = std::max(l2, 0.0f), l[2] = std::max(l3, 0.0f);
    const float sum = l[0] + l[1] + l[2];
    for (int i = 0; i < 3; i++) l[i] /= sum;
    return true;
  };
  for (float e : {1e-4f, 0.02f})
    for (int i = 0; i < 9; i++) {
      static const int order[9][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
      int ix = cx + order[i][0], iz = cz + order[i][1];
      if (ix < 0 || iz < 0 || ix + 1 >= nx_ || iz + 1 >= nz_) continue;
      auto at = [&](int a, int b) { return size_t(iz + b) * size_t(nx_) + size_t(ix + a); };
      const size_t v00 = at(0, 0), v10 = at(1, 0), v01 = at(0, 1), v11 = at(1, 1);
      if (flip_[size_t(iz) * size_t(nx_) + size_t(ix)]) {
        if (in(v00, v01, v11, e) || in(v00, v11, v10, e)) return true;
      } else if (in(v00, v01, v10, e) || in(v10, v01, v11, e)) {
        return true;
      }
    }
  return false;
}

Terrain::LandLook Terrain::landLookAt(float x, float z) const {
  LandLook o;
  size_t k[3];
  float l[3];
  // (Flat-shaded land, or off the block: its cell's own colour.)
  if (!smooth || vn_.empty() || vu_.empty() || !triangleAt(x, z, k, l)) {
    o.col = groundAt(x, z, &o.m0);
    o.n = normalAt(x, z);
    o.u = 2.0f;
    if (!vu_.empty()) {
      const int gx = std::clamp(int(std::lround((x - minX) / cell_)), 0, nx_ - 1);
      const int gz = std::clamp(int(std::lround((z - minZ) / cell_)), 0, nz_ - 1);
      o.u = vu_[size_t(gz) * size_t(nx_) + size_t(gx)];
    }
    return o;
  }
  float r = 0, g = 0, b = 0;
  Vector3 n{0, 0, 0};
  float u = 0;
  float w[256] = {};
  for (int i = 0; i < 3; i++) {
    const Color c = vc_[k[i]];
    r += l[i] * c.r, g += l[i] * c.g, b += l[i] * c.b;
    n = Vector3Add(n, Vector3Scale(vn_[k[i]], l[i]));
    u += l[i] * vu_[k[i]];
    w[vm_[k[i]]] += l[i];
  }
  o.col = Color{uint8_t(std::lround(std::clamp(r, 0.0f, 255.0f))), uint8_t(std::lround(std::clamp(g, 0.0f, 255.0f))),
                uint8_t(std::lround(std::clamp(b, 0.0f, 255.0f))), 255};
  o.n = Vector3Normalize(n);
  o.u = u;
  // The two strongest of the (up to three) materials, renormalised.
  uint8_t m0 = vm_[k[0]], m1 = 0;
  for (int i = 0; i < 3; i++)
    if (w[vm_[k[i]]] > w[m0]) m0 = vm_[k[i]];
  for (int i = 0; i < 3; i++)
    if (vm_[k[i]] != m0 && (m1 == 0 || w[vm_[k[i]]] > w[m1])) m1 = vm_[k[i]];
  o.m0 = m0, o.m1 = m1;
  o.w1 = m1 ? w[m1] / std::max(w[m0] + w[m1], 1e-6f) : 0.0f;
  return o;
}

Color Terrain::groundAt(float x, float z, uint8_t* material) const {
  int ix = std::clamp(int(std::floor((x - minX) / cell_)), 0, nx_ - 1);
  int iz = std::clamp(int(std::floor((z - minZ) / cell_)), 0, nz_ - 1);
  size_t k = size_t(iz) * size_t(nx_) + size_t(ix);
  if (material) *material = gm_.empty() ? 0 : gm_[k];
  return gc_.empty() ? Color{128, 128, 128, 255} : gc_[k];
}
float Terrain::roadSAt(float x, float z) const {
  // The nearest grid point's: it jumps between bits of road, so no blending.
  int ix = std::clamp(int(std::lround((x - minX) / cell_)), 0, nx_ - 1);
  int iz = std::clamp(int(std::lround((z - minZ) / cell_)), 0, nz_ - 1);
  return s_[size_t(iz) * size_t(nx_) + size_t(ix)];
}

Vector3 Terrain::normalAt(float x, float z) const {
  float e = cell_;
  float hx = heightAt(x + e, z) - heightAt(x - e, z), hz = heightAt(x, z + e) - heightAt(x, z - e);
  return Vector3Normalize({-hx, 2 * e, -hz});
}

bool Terrain::inside(float x, float z, float margin) const {
  return x > minX + margin && x < maxX - margin && z > minZ + margin && z < maxZ - margin;
}

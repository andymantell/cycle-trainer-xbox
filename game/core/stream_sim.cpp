#include "stream_sim.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define STREAM_SSE 1
#endif

#include "biome.h"
#include "stage.h"

bool gStreams = true;
bool gRiverCalm = true;

namespace {

constexpr float kG = 9.81f;
constexpr int N = StreamSim::kN;
constexpr size_t kCells = size_t(N) * size_t(N);

float ramp(float a, float b, float x) {
  const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}

float hashAt(int x, int z) {
  uint32_t h = uint32_t(x) * 374761393u + uint32_t(z) * 668265263u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return float((h ^ (h >> 16)) & 0xFFFF) / 65535.0f;
}
float lumps(float x, float z) {  // smooth noise, 0..1, a lump about 1 across
  const float fx = std::floor(x), fz = std::floor(z);
  const float tx = ramp(0, 1, x - fx), tz = ramp(0, 1, z - fz);
  const int ix = int(fx), iz = int(fz);
  const float a = hashAt(ix, iz), b = hashAt(ix + 1, iz), c = hashAt(ix, iz + 1), d = hashAt(ix + 1, iz + 1);
  return (a + (b - a) * tx) * (1 - tz) + (c + (d - c) * tx) * tz;
}

// A float as a half (the current's few m/s: no infinities to mind).
uint16_t toHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  const int e = int((x >> 23) & 0xFF) - 112;
  if (e <= 0) return uint16_t(sign);
  if (e >= 31) return uint16_t(sign | 0x7BFF);
  return uint16_t(sign | uint32_t(e) << 10 | ((x >> 13) & 0x3FF));
}

// The water is worked out four squares at a time (the Xbox's cores are slow
// ones: a square at a time took it 34-50 ms a frame). Each kernel below is
// written once and run on F4, and on F1 for the last few of a row.
struct F1 {
  static constexpr int kWide = 1;
  using Mask = bool;
  float v;
  F1(float a) : v(a) {}
  static F1 at(const float* p) { return *p; }
  void to(float* p) const { *p = v; }
};
inline F1 operator+(F1 a, F1 b) { return a.v + b.v; }
inline F1 operator-(F1 a, F1 b) { return a.v - b.v; }
inline F1 operator*(F1 a, F1 b) { return a.v * b.v; }
inline bool operator>(F1 a, F1 b) { return a.v > b.v; }
inline bool operator>=(F1 a, F1 b) { return a.v >= b.v; }
inline F1 pick(bool m, F1 a, F1 b) { return m ? a : b; }
inline F1 lower(F1 a, F1 b) { return std::min(a.v, b.v); }
inline F1 upper(F1 a, F1 b) { return std::max(a.v, b.v); }
inline F1 size(F1 a) { return std::fabs(a.v); }
inline F1 root(F1 a) { return std::sqrt(a.v); }
inline bool none_of(bool m) { return !m; }
inline F1 one_over(F1 a) { return 1 / a.v; }
#ifdef STREAM_SSE
struct F4 {
  static constexpr int kWide = 4;
  struct Mask {
    __m128 m;
  };
  __m128 v;
  F4(__m128 a) : v(a) {}
  F4(float a) : v(_mm_set1_ps(a)) {}
  static F4 at(const float* p) { return _mm_loadu_ps(p); }
  void to(float* p) const { _mm_storeu_ps(p, v); }
};
inline F4 operator+(F4 a, F4 b) { return _mm_add_ps(a.v, b.v); }
inline F4 operator-(F4 a, F4 b) { return _mm_sub_ps(a.v, b.v); }
inline F4 operator*(F4 a, F4 b) { return _mm_mul_ps(a.v, b.v); }
inline F4::Mask operator>(F4 a, F4 b) { return {_mm_cmpgt_ps(a.v, b.v)}; }
inline F4::Mask operator>=(F4 a, F4 b) { return {_mm_cmpge_ps(a.v, b.v)}; }
inline F4 pick(F4::Mask m, F4 a, F4 b) { return _mm_or_ps(_mm_and_ps(m.m, a.v), _mm_andnot_ps(m.m, b.v)); }
inline F4 lower(F4 a, F4 b) { return _mm_min_ps(a.v, b.v); }
inline F4 upper(F4 a, F4 b) { return _mm_max_ps(a.v, b.v); }
inline F4 size(F4 a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a.v); }
inline bool none_of(F4::Mask m) { return _mm_movemask_ps(m.m) == 0; }
inline F4 root(F4 a) { return _mm_sqrt_ps(a.v); }
// 1 / a to about 22 bits: the estimate, bettered once. (A real division
// holds an Xbox core up for some 19 cycles, and there are ten a square.)
inline F4 one_over(F4 a) {
  const __m128 r = _mm_rcp_ps(a.v);
  return _mm_sub_ps(_mm_add_ps(r, r), _mm_mul_ps(_mm_mul_ps(r, r), a.v));
}
#else
using F4 = F1;
#endif
template <class F>
inline F within(F a, float lo, float hi) { return lower(upper(a, F(lo)), F(hi)); }

// van Leer's limiter: half the slope to add going downstream, none at a peak.
template <class F>
inline F half(F a, F b) {
  const F ab = a * b;
  const auto same = ab > F(0.0f);
  return pick(same, ab * one_over(pick(same, a + b, F(1.0f))), F(0.0f));
}

// fn(i, F4 or F1) over every square of the rows, in order. again: fn may
// do a square twice over (it writes nothing it reads), so a row's last few
// go four at a time too.
template <class Spans, class Fn>
inline void across(const Spans& rows, bool again, Fn&& fn) {
  for (const auto& s : rows) {
    int i = s.z * N + s.a;
    const int end = s.z * N + s.b;
    for (; i + F4::kWide <= end; i += F4::kWide) fn(i, F4(0.0f));
    if (again && i < end && s.b - s.a >= F4::kWide) {
      fn(end - F4::kWide, F4(0.0f));
      continue;
    }
    for (; i < end; i++) fn(i, F1(0.0f));
  }
}

// Numbers too small to matter (foam all but gone) taken as none: a core
// slows many times over on them. For as long as this lives, on this thread.
struct NoTinies {
#ifdef STREAM_SSE
  unsigned was = _mm_getcsr();
  NoTinies() { _mm_setcsr(was | 0x8040); }
  ~NoTinies() { _mm_setcsr(was); }
#endif
};

}  // namespace

bool StreamSim::mine(const Terrain& t) const {
  for (const Terrain::Channel& ch : t.channels())
    if (ch.river == rivers_) return true;
  return false;
}

// What a channel carries, and how it runs at each of its points. The flow:
// what its slope near the rider's way gives a stony stream (Manning's
// formula, n 0.05), what all but a quarter of its points there could each
// carry (at the middle of them, the narrow and the level ones backed up a
// hand's breadth over their stones). A river's, by its rapids: its pools
// would hold far more than they ever carry.
void StreamSim::learn(const Stage& st, size_t k) {
  Flow& fl = flows_[k];
  if (fl.known) return;
  fl.known = true;
  const Terrain& t = *st.terrain;
  const Terrain::Channel& ch = t.channels()[k];
  const size_t n = ch.pts.size();
  std::vector<float> area(n), deep(n), fall(n), would, near;
  for (size_t i = 0; i < n; i++) {
    deep[i] = std::max(0.08f, ch.pts[i].y - t.surfaceAt(ch.pts[i].x, ch.pts[i].z));
    area[i] = 2 * std::max(ch.half[i], 0.1f) * deep[i] * 0.72f;  // (its bed curves up to the edges)
    const size_t a = i >= 4 ? i - 4 : 0, b = std::min(n - 1, i + 4);
    float run = 0;
    for (size_t j = a + 1; j <= b; j++) run += std::hypot(ch.pts[j].x - ch.pts[j - 1].x, ch.pts[j].z - ch.pts[j - 1].z);
    fall[i] = std::max(0.0f, ch.pts[a].y - ch.pts[b].y) / std::max(run, 0.5f);
    const float v = std::clamp(std::pow(deep[i] * 0.7f, 0.667f) * std::sqrt(std::max(fall[i], 0.002f)) / (ch.river ? 0.042f : 0.05f), 0.35f, ch.river ? 2.4f : 1.4f);
    would.push_back(area[i] * v);
    if (t.roadDistAt(ch.pts[i].x, ch.pts[i].z) < (ch.river ? 45 : 25) && (ch.group.empty() || ch.group[i] == 0) && (ch.rapid.empty() || ch.rapid[i] > 0.8f)) near.push_back(would.back());
  }
  std::vector<float>& of = near.empty() ? would : near;
  if (of.empty()) return;
  const size_t which = ch.river ? of.size() * 6 / 10 : of.size() / 4;
  std::nth_element(of.begin(), of.begin() + long(which), of.end());
  fl.q = of[which];
  fl.v.resize(n), fl.drag.resize(n);
  for (size_t i = 0; i < n; i++) {
    fl.v[i] = std::clamp(fl.q / area[i], 0.05f, 2.5f);
    // (Three fifths of it: the stones in the way do the rest. In a river's
    // rapids, with more of them, a quarter.)
    const float bed = ch.rapid.empty() ? 0.6f : 0.6f - 0.35f * ch.rapid[i];
    fl.drag[i] = std::clamp(bed * kG * fall[i] * deep[i] / (fl.v[i] * fl.v[i]), 0.015f, 1.0f);
  }
}

bool StreamSim::follow(const Stage& st, Vector3 focus) {
  constexpr int kSnap = 32;  // cells: the window moves 3.2 m at a time
  const float snap = kSnap * dx_;
  const bool anew = stage_ != &st || stageIndex_ != st.index || in_.empty();
  if (anew) {
    stage_ = &st, stageIndex_ = st.index;
    flows_.assign(st.terrain->channels().size(), {});
    in_.assign(kCells, 0), tint_.assign(kCells, Color{});
    for (auto* v : {&b_, &e_, &h_, &f_, &de_, &du_, &dw_, &cd_, &ez_, &u_, &w_, &qu_, &qw_, &u2_, &w2_, &f2_, &ou_, &ow_, &s_, &off_, &even_}) v->assign(kCells, 0.0f);
  }
  const float cx = x0_ + span_ / 2, cz = z0_ + span_ / 2;
  if (!anew && std::fabs(focus.x - cx) < snap * 0.75f && std::fabs(focus.z - cz) < snap * 0.75f) return wet_ > 0;
  const float nx = std::floor((focus.x - span_ / 2) / snap + 0.5f) * snap, nz = std::floor((focus.z - span_ / 2) / snap + 0.5f) * snap;
  const int sx = anew ? N : int(std::lround((nx - x0_) / dx_)), sz = anew ? N : int(std::lround((nz - z0_) / dx_));
  x0_ = nx, z0_ = nz;
  // What the window still covers keeps its water.
  std::vector<uint8_t> kept(kCells, 0);
  if (std::abs(sx) < N && std::abs(sz) < N) {
    auto shift = [&](auto& v) {
      auto old = v;
      for (int z = std::max(0, -sz); z < std::min(N, N - sz); z++)
        for (int x = std::max(0, -sx); x < std::min(N, N - sx); x++) v[size_t(z * N + x)] = old[size_t((z + sz) * N + x + sx)];
    };
    for (auto* v : {&b_, &e_, &f_, &u_, &w_, &s_, &ez_}) shift(*v);
    shift(in_);
    for (int z = std::max(0, -sz); z < std::min(N, N - sz); z++)
      for (int x = std::max(0, -sx); x < std::min(N, N - sx); x++) kept[size_t(z * N + x)] = in_[size_t(z * N + x)];
  }
  fill(st, kept);
  return wet_ > 0;
}

// The channels in the window: which squares are theirs, and for those not
// kept from before the bed and the water as it starts.
void StreamSim::fill(const Stage& st, const std::vector<uint8_t>& kept) {
  const Terrain& t = *st.terrain;
  const float x1 = x0_ + span_, z1 = z0_ + span_;
  std::fill(in_.begin(), in_.end(), uint8_t(0));
  // (Kept, but held at the old window's edge till now: it starts afresh, as what's new does.)
  std::vector<uint8_t> held(rivers_ ? kCells : 0);
  for (size_t c = 0; c < held.size(); c++) held[c] = kept[c] && ez_[c] > 0;
  std::vector<float> edge(kCells, FLT_MAX);  // how far outside its water's edge each is, of the nearest channel
  const std::vector<Terrain::Channel>& chans = t.channels();
  for (size_t k = 0; k < chans.size(); k++) {
    const Terrain::Channel& ch = chans[k];
    if (ch.river != rivers_) continue;
    const size_t n = ch.pts.size();
    for (size_t i = 0; i + 1 < n; i++) {
      const Vector3 p = ch.pts[i], q = ch.pts[i + 1];
      const float out = rivers_ ? 0.9f : 0.55f, R = std::max(ch.half[i], ch.half[i + 1]) + out;
      if (std::max(p.x, q.x) + R < x0_ || std::min(p.x, q.x) - R > x1 || std::max(p.z, q.z) + R < z0_ || std::min(p.z, q.z) - R > z1) continue;
      learn(st, k);
      const Flow& fl = flows_[k];
      if (fl.v.empty()) break;
      const float ex = q.x - p.x, ez = q.z - p.z, l2 = std::max(ex * ex + ez * ez, 1e-6f), l = std::sqrt(l2);
      // (Never the window's outermost squares: every one worked out has neighbours.)
      const int xa = std::max(2, int((std::min(p.x, q.x) - R - x0_) / dx_)), xb = std::min(N - 3, int((std::max(p.x, q.x) + R - x0_) / dx_) + 1);
      const int za = std::max(2, int((std::min(p.z, q.z) - R - z0_) / dx_)), zb = std::min(N - 3, int((std::max(p.z, q.z) + R - z0_) / dx_) + 1);
      for (int z = za; z <= zb; z++)
        for (int x = xa; x <= xb; x++) {
          const float px = x0_ + (float(x) + 0.5f) * dx_, pz = z0_ + (float(z) + 0.5f) * dx_;
          const float s = std::clamp(((px - p.x) * ex + (pz - p.z) * ez) / l2, 0.0f, 1.0f);
          const float d = std::hypot(p.x + ex * s - px, p.z + ez * s - pz);
          const float in = std::min({px - x0_, x1 - px, pz - z0_, z1 - pz}) - inset_;
          const float H = ch.half[i] + (ch.half[i + 1] - ch.half[i]) * s;
          const size_t c = size_t(z * N + x);
          if (in < 0 || d - H > out || d - H >= edge[c]) continue;
          edge[c] = d - H;
          in_[c] = 1;
          de_[c] = p.y + (q.y - p.y) * s;
          const float v = (fl.v[i] + (fl.v[i + 1] - fl.v[i]) * s) * 1.3f * (1 - 0.75f * std::min(1.0f, (d / std::max(H, 0.1f)) * (d / std::max(H, 0.1f))));
          du_[c] = v * ex / l, dw_[c] = v * ez / l;
          cd_[c] = fl.drag[i] + (fl.drag[i + 1] - fl.drag[i]) * s;
          const float fromEnd = std::min((float(i) + s) * l, (float(n - 2 - i) + 1 - s) * l);
          ez_[c] = std::max(1 - ramp(0.3f, ease_, in), 1 - ramp(0.3f, 1.5f, fromEnd));
        }
    }
  }
  wet_ = 0;
  const Color water = biome(st.course.biome).waterTop;
  for (size_t c = 0; c < kCells; c++) {
    if (!in_[c]) {
      u_[c] = w_[c] = qu_[c] = qw_[c] = f_[c] = h_[c] = 0;
      continue;
    }
    if (!kept[c]) {
      const float px = x0_ + (float(c % size_t(N)) + 0.5f) * dx_, pz = z0_ + (float(c / size_t(N)) + 0.5f) * dx_;
      b_[c] = t.surfaceAt(px, pz);
      // Cobbles too small for the land's own mesh: under the water only.
      if (b_[c] < de_[c]) b_[c] += 0.07f * (lumps(px * 2.3f, pz * 2.3f) - 0.45f) + 0.04f * (lumps(px * 5.1f + 9, pz * 5.1f) - 0.5f);
    }
  }
  // The stones standing in it, each its own shape: the highest of its
  // triangles over each square.
  for (const Scenery::Wading& s : st.scenery.wading) {
    const float r = s.reach;
    if (s.m.m12 + r < x0_ || s.m.m12 - r > x1 || s.m.m14 + r < z0_ || s.m.m14 - r > z1) continue;
    const std::string mid = s.name + "_mid";
    const Soup& sp = part(hasPart(mid) ? mid : s.name);
    for (size_t i = 0; i + 2 < sp.pos.size(); i += 3) {
      Vector3 v[3];
      for (int j = 0; j < 3; j++) {
        v[j] = Vector3Transform(sp.pos[i + size_t(j)], s.m);
        v[j].x = (v[j].x - x0_) / dx_ - 0.5f, v[j].z = (v[j].z - z0_) / dx_ - 0.5f;
      }
      const float det = (v[1].x - v[0].x) * (v[2].z - v[0].z) - (v[2].x - v[0].x) * (v[1].z - v[0].z);
      if (std::fabs(det) < 1e-6f) continue;
      const int xa = std::max(2, int(std::ceil(std::min({v[0].x, v[1].x, v[2].x})))), xb = std::min(N - 3, int(std::floor(std::max({v[0].x, v[1].x, v[2].x}))));
      const int za = std::max(2, int(std::ceil(std::min({v[0].z, v[1].z, v[2].z})))), zb = std::min(N - 3, int(std::floor(std::max({v[0].z, v[1].z, v[2].z}))));
      for (int z = za; z <= zb; z++)
        for (int x = xa; x <= xb; x++) {
          const size_t c = size_t(z * N + x);
          if (!in_[c] || kept[c]) continue;
          const float l1 = ((float(x) - v[0].x) * (v[2].z - v[0].z) - (v[2].x - v[0].x) * (float(z) - v[0].z)) / det;
          const float l2 = ((v[1].x - v[0].x) * (float(z) - v[0].z) - (float(x) - v[0].x) * (v[1].z - v[0].z)) / det;
          if (l1 < 0 || l2 < 0 || l1 + l2 > 1) continue;
          b_[c] = std::max(b_[c], v[0].y + l1 * (v[1].y - v[0].y) + l2 * (v[2].y - v[0].y));
        }
    }
  }
  if (rivers_ && gRiverCalm) settleNew(kept, held);
  for (size_t c = 0; c < kCells; c++) {
    if (!in_[c]) continue;
    wet_++;
    tint_[c] = water;
    if (!kept[c]) {
      e_[c] = std::max(de_[c] + off_[c], b_[c]);
      const bool dry = e_[c] - b_[c] < kDry;
      u_[c] = in_[c - 1] && !dry ? du_[c] : 0.0f, w_[c] = in_[c - size_t(N)] && !dry ? dw_[c] : 0.0f, f_[c] = 0;
    }
    if (rivers_ && gRiverCalm && held[c]) e_[c] = s_[c] = de_[c] + off_[c];
    e_[c] = std::max(e_[c], b_[c]);
    h_[c] = e_[c] - b_[c];
    if (!kept[c]) s_[c] = e_[c];
  }
  rows_.clear();
  for (int z = 0; z < N; z++)
    for (int x = 0; x < N;) {
      if (!in_[size_t(z * N + x)]) {
        x++;
        continue;
      }
      const int a = x;
      while (x < N && in_[size_t(z * N + x)]) x++;
      rows_.push_back({z, a, x});
    }
  eased_.clear(), near_.clear();
  for (int z = 1; z < N - 1; z++)
    for (int x = 1; x < N - 1; x++) {
      const size_t c = size_t(z * N + x);
      ou_[c] = in_[c] && in_[c - 1] ? 1.0f : 0.0f, ow_[c] = in_[c] && in_[c - size_t(N)] ? 1.0f : 0.0f;
      if (in_[c] && ez_[c] > 0) eased_.push_back(int(c));
      bool by = false;
      for (int dz = -N; dz <= N; dz += N)
        for (int dx = -1; dx <= 1; dx++) by |= in_[size_t(int(c) + dz + dx)] != 0;
      if (by) near_.push_back({uint16_t(x), uint16_t(z)});
    }
}

// The level each square new to the window starts at. A river's water stands
// some centimetres off the channel's own level once it has settled, more in
// one place than another: started at the channel's, each new stretch found
// that by a wave a few centimetres high running straight across the river.
// So it starts as far off as the settled water beside it stands, square by
// square outwards from that.
void StreamSim::settleNew(const std::vector<uint8_t>& kept, const std::vector<uint8_t>& held) {
  constexpr float kMost = 0.15f;
  std::vector<uint8_t> known(kCells, 0);
  std::vector<int> edge, next;
  std::vector<float> to;
  const int by[8] = {-1, 1, -N, N, -N - 1, -N + 1, N - 1, N + 1};
  // The channel's level, evened out over a metre: taken from the nearest of
  // its lengths, it steps where they meet round a bend. (A slope stays one.)
  std::vector<int> mine;
  for (size_t c = 0; c < kCells; c++)
    if (in_[c]) mine.push_back(int(c));
  even_ = de_;
  to.resize(mine.size());
  for (int pass = 0; pass < 16; pass++) {
    for (size_t k = 0; k < mine.size(); k++) {
      const int c = mine[k];
      float sum = even_[size_t(c)], n = 1;
      for (int o : by)
        // (In pairs across it, so a slope isn't flattened at the banks.)
        if (in_[size_t(c + o)] && in_[size_t(c - o)]) sum += even_[size_t(c + o)], n += 1;
      to[k] = sum / n;
    }
    for (size_t k = 0; k < mine.size(); k++) even_[size_t(mine[k])] = to[k];
  }
  std::fill(off_.begin(), off_.end(), 0.0f);
  for (size_t c = 0; c < kCells; c++)
    if (in_[c] && kept[c] && !held[c] && e_[c] - b_[c] > kDry) known[c] = 1, off_[c] = std::clamp(e_[c] - even_[c], -kMost, kMost);
  // (known: 1 has a level, 2 is in line for one.)
  auto beside = [&](int c) {
    for (int o : by)
      if (in_[size_t(c + o)] && !known[size_t(c + o)]) known[size_t(c + o)] = 2, next.push_back(c + o);
  };
  for (size_t c = 0; c < kCells; c++)
    if (known[c] == 1) beside(int(c));
  while (!next.empty()) {
    edge.swap(next), next.clear(), to.clear();
    for (int c : edge) {
      float sum = 0, n = 0;
      for (int o : by)
        if (known[size_t(c + o)] == 1) sum += off_[size_t(c + o)], n += 1;
      to.push_back(n > 0 ? sum / n : 0.0f);
    }
    for (size_t k = 0; k < edge.size(); k++) off_[size_t(edge[k])] = to[k], known[size_t(edge[k])] = 1;
    for (int c : edge) beside(c);
  }
  for (int c : mine) off_[size_t(c)] += even_[size_t(c)] - de_[size_t(c)];
}

// One step of the shallow water equations: velocities on the squares'
// sides, levels in their middles (Stelling and Duinmeijer 2003: momentum
// kept, so a fast shallow run breaks into slow deep water as it should,
// and dry squares wet and dry without fuss).
void StreamSim::step(float dt, const StreamPush* push, int pushes) {
  const float *b = b_.data(), *u = u_.data(), *w = w_.data(), *cd = cd_.data(), *ou = ou_.data(), *ow = ow_.data();
  float *e = e_.data(), *h = h_.data(), *qu = qu_.data(), *qw = qw_.data(), *u2 = u2_.data(), *w2 = w2_.data();
  const uint8_t* in = in_.data();
  constexpr float kDx = StreamSim::kDx;
  const float g = kG * dt / dx_, idx = dt / dx_, most = 0.22f * dx_ / dt;
  // The flow through each side: the depth coming from upstream, over the higher bed.
  auto flows = [&] {
    across(rows_, true, [&](int i, auto wide) {
      using F = decltype(wide);
      const F ei = F::at(e + i), hi = F::at(h + i), bi = F::at(b + i);
      auto through = [&](int o, F v, F open) {
        const auto on = v > F(0.0f);
        const F d = upper(F(0.0f), pick(on, F::at(e + o), ei) - upper(F::at(b + o), bi)), lim = F(most) * pick(on, F::at(h + o), hi);
        return open * lower(upper(d * v, F(0.0f) - lim), lim);
      };
      through(i - 1, F::at(u + i), F::at(ou + i)).to(qu + i);
      through(i - N, F::at(w + i), F::at(ow + i)).to(qw + i);
    });
  };
  flows();
  // How each side's water speeds up: carried by the flow, pushed by the slope of the level, held by the bed.
  across(rows_, true, [&](int i, auto wide) {
    using F = decltype(wide);
    const F none(0.0f), ei = F::at(e + i), hi = F::at(h + i), bi = F::at(b + i), ci = F::at(cd + i);
    auto side = [&](const float* v, const float* q, const float* p, int o, int O, const float* open) {
      // v through this side (from square i - o to i), q its flow; p the
      // flow across it; o, O: a square along v, and across it.
      const int l = i - o;
      const F el = F::at(e + l), vi = F::at(v + i), vl = F::at(v + l), vr = F::at(v + i + o), vd = F::at(v + i - O), vu = F::at(v + i + O);
      const auto wet = upper(el, ei) - upper(F::at(b + l), bi) > F(kDry);
      if (none_of(wet)) return none;  // (the banks: about a third of the squares)
      const F hb = one_over(upper(F(0.5f) * (F::at(h + l) + hi), F(0.02f)));
      const F qi = F::at(q + i), pl = F::at(p + l), pi = F::at(p + i), plO = F::at(p + l + O), piO = F::at(p + i + O);
      const F q1 = F(0.5f) * (qi + F::at(q + i + o)), q0 = F(0.5f) * (F::at(q + l) + qi);
      const F p1 = F(0.5f) * (plO + piO), p0 = F(0.5f) * (pl + pi);
      const F a0 = vi - vl, a1 = vr - vi, c0 = vi - vd, c1 = vu - vi;
      // (Each term is the difference from vi of the speed the flow brings, second order, limited.)
      const auto fq1 = q1 >= none, fq0 = q0 >= none, fp1 = p1 >= none, fp0 = p0 >= none;
      const F s1h = half(a1, pick(fq1, a0, F::at(v + i + 2 * o) - vr)), s1 = pick(fq1, s1h, a1 - s1h);
      const F s0h = half(a0, pick(fq0, vl - F::at(v + l - o), a1)), s0 = pick(fq0, s0h - a0, none - s0h);
      const F r1h = half(c1, pick(fp1, c0, F::at(v + i + 2 * O) - vu)), r1 = pick(fp1, r1h, c1 - r1h);
      const F r0h = half(c0, pick(fp0, vd - F::at(v + i - 2 * O), c1)), r0 = pick(fp0, r0h - c0, none - r0h);
      const F carried = (q1 * s1 - q0 * s0 + p1 * r1 - p0 * r0) * hb;
      const F over = F(0.25f) * (size(pl) + size(pi) + size(plO) + size(piO)) * hb;
      const F fast = root(vi * vi + over * over);
      const F to = (vi - F(idx) * carried - F(g) * (ei - el)) * one_over(F(1.0f) + F(dt * 0.5f) * (F::at(cd + l) + ci) * fast * hb);
      return pick(wet, F::at(open + i) * within(to, -4.0f, 4.0f), none);
    };
    side(u, qu, qw, 1, N, ou).to(u2 + i);
    side(w, qw, qu, N, 1, ow).to(w2 + i);
  });
  // The wheels: the water they're in goes with them, some of it.
  for (int k = 0; k < pushes; k++) {
    const StreamPush& p = push[k];
    const int R = int(std::ceil(p.r / dx_)) + 1, cx = int((p.p.x - x0_) / dx_), cz = int((p.p.z - z0_) / dx_);
    if (cx < R + 3 || cz < R + 3 || cx > N - R - 4 || cz > N - R - 4) continue;
    for (int z = cz - R; z <= cz + R; z++)
      for (int x = cx - R; x <= cx + R; x++) {
        const int i = z * N + x;
        if (!in[i] || h[i] < kDry || p.p.y > e[i]) continue;  // (not from up on a bridge)
        const float d = std::hypot(x0_ + (float(x) + 0.5f) * dx_ - p.p.x, z0_ + (float(z) + 0.5f) * dx_ - p.p.z);
        const float share = 0.4f * std::max(0.0f, 1 - d / (p.r + dx_)) * std::min(1.0f, dt * 60);
        if (in[i - 1]) u2[i] += (std::clamp(p.v.x, -2.2f, 2.2f) - u2[i]) * share;
        if (in[i - N]) w2[i] += (std::clamp(p.v.z, -2.2f, 2.2f) - w2[i]) * share;
      }
  }
  u_.swap(u2_), w_.swap(w2_);
  u = u_.data(), w = w_.data();
  flows();
  // The levels, and the foam: made where the flow runs together and breaks
  // (fast into slow), carried off with it, gone in a second or two.
  const float *f = f_.data(), *du = du_.data(), *dw = dw_.data(), *de = de_.data(), *ez = ez_.data(), *off = off_.data();
  float* f2 = f2_.data();
  const float fade = std::exp(-dt / 0.9f);
  across(rows_, false, [&](int i, auto wide) {
    using F = decltype(wide);
    const F none(0.0f), one(1.0f);
    const F ui = F::at(u + i), ur = F::at(u + i + 1), wi = F::at(w + i), wd = F::at(w + i + N), hi = F::at(h + i);
    const F cu = F(0.5f) * (ui + ur), cw = F(0.5f) * (wi + wd);
    // (Foam: from where the water here has come.)
    const auto right = none > cu, below = none > cw;
    const F ax = lower(size(cu) * F(idx), F(0.999f)), az = lower(size(cw) * F(idx), F(0.999f));
    const F side = pick(right, F::at(f + i + 1), F::at(f + i - 1)), next = pick(below, F::at(f + i + N), F::at(f + i - N));
    const F corner = pick(below, pick(right, F::at(f + i + N + 1), F::at(f + i + N - 1)), pick(right, F::at(f + i - N + 1), F::at(f + i - N - 1)));
    const F came = (F::at(f + i) * (one - ax) + side * ax) * (one - az) + (next * (one - ax) + corner * ax) * az;
    const F shut = (ui - ur + wi - wd) * F(1 / kDx);  // how fast it runs together (1/s, of a stream's squares: a river's, wider, break as readily)
    const F deep = within((hi - F(0.01f)) * F(1 / 0.03f), 0.0f, 1.0f);
    const F made = upper(none, shut - F(2.5f)) * lower(one, root(cu * cu + cw * cw) * F(1 / 0.8f)) * deep * deep * (F(3.0f) - F(2.0f) * deep);
    pick(hi > F(kDry), lower(one, came * F(fade) + made * F(dt * 1.3f)), none).to(f2 + i);
    const F to = upper(none, hi + F(idx) * (F::at(qu + i) - F::at(qu + i + 1) + F::at(qw + i) - F::at(qw + i + N)));
    to.to(h + i), (F::at(b + i) + to).to(e + i);
  });
  f_.swap(f2_);
  // Water seeps in under the stones where a reach has run low, and away
  // where it stands well too high, so the channel stays filled about as it
  // was cut however its stones happen to dam it. (A few centimetres
  // either way are the stream's own business.)
  const float seep = 1 - std::exp(-dt / 1.2f);
  across(rows_, false, [&](int i, auto wide) {
    using F = decltype(wide);
    const F none(0.0f), bi = F::at(b + i), hi = F::at(h + i), di = F::at(de + i), off = di - F::at(e + i);
    const F by = upper(off - F(0.06f), none) + lower(off + F(0.04f), none);
    const F to = pick(di > bi, upper(none, hi + by * F(seep)), hi);
    to.to(h + i), (bi + to).to(e + i);
  });
  // Eased to the channel's own at the edges and ends.
  for (const int i : eased_) {
    const float k = 1 - std::exp(-dt * 10 * ez[i]);
    e[i] = std::max(b[i], e[i] + (de[i] + off[i] - e[i]) * k), h[i] = e[i] - b[i];
    if (h[i] < kDry) continue;
    if (in[i - 1]) u_[size_t(i)] += (du[i] - u[i]) * k;
    if (in[i - N]) w_[size_t(i)] += (dw[i] - w[i]) * k;
  }
}

void StreamSim::run(float dt, const StreamPush* push, int pushes) {
  if (!wet_ || dt <= 0) return;
  const int n = std::max(1, int(std::ceil(dt / step_ - 1e-3f)));
  const float each = dt / float(n);
  const NoTinies quick;
  std::vector<StreamPush> at(push, push + pushes);
  for (int k = 0; k < n; k++) {
    // (The wheels where they were at each step, up to where they are now.)
    for (int j = 0; j < pushes; j++) at[size_t(j)].p = Vector3Subtract(push[j].p, Vector3Scale(push[j].v, dt - each * float(k + 1)));
    step(each, at.data(), pushes);
  }
  if (!rivers_) return;
  const float k = 1 - std::exp(-dt / kCalm);
  for (const Span& r : rows_)
    for (size_t c = size_t(r.z * N + r.a), end = size_t(r.z * N + r.b); c < end; c++) s_[c] = h_[c] > kDry ? s_[c] + (e_[c] - s_[c]) * k : e_[c];
}

void StreamSim::surface(StreamSurface& out, float x, float z, float half) const {
  out.verts.clear(), out.index.clear();
  const float room = span_ / 2 - inset_ - 4 * dx_;
  const float mx = x0_ + span_ / 2, mz = z0_ + span_ / 2;
  out.x = std::clamp(x, mx - room + half, mx + room - half), out.z = std::clamp(z, mz - room + half, mz + room - half), out.half = half;
  if (half > room) out.x = mx, out.z = mz, out.half = room;
  if (!wet_) return;
  // Each square's level; where it's dry, its wet neighbours', so the sheet
  // runs on into the bank and the stones and meets them at the water's
  // line, not in steps a square wide.
  const std::vector<float>& level = rivers_ && gRiverCalm ? s_ : e_;
  static thread_local std::vector<float> lv;
  static thread_local std::vector<uint32_t> id;
  constexpr float kNone = -FLT_MAX;
  if (lv.empty()) lv.assign(kCells, kNone), id.assign(kCells, UINT32_MAX);  // (and left so below)
  const int xa = std::max(2, int((out.x - out.half - x0_) / dx_) - 1), xb = std::min(N - 3, int((out.x + out.half - x0_) / dx_) + 1);
  const int za = std::max(2, int((out.z - out.half - z0_) / dx_) - 1), zb = std::min(N - 3, int((out.z + out.half - z0_) / dx_) + 1);
  auto wetAt = [&](size_t c) { return h_[c] > kDry; };  // (0 where there's no channel)
  // (Only the squares in the channels and those beside them: a small part of the window.)
  for (const Cell& at : near_) {
    const int xx = at.x, zz = at.z;
    if (xx < xa || xx > xb || zz < za || zz > zb) continue;
    const size_t c = size_t(zz * N + xx);
    float sum = 0, n = 0;
    if (wetAt(c)) {
      // (A little smoothed: a step's own chatter from square to square isn't a wave.)
      sum = 4 * level[c], n = 4;
      for (size_t o : {c - 1, c + 1, c - size_t(N), c + size_t(N)})
        if (wetAt(o)) sum += level[o], n += 1;
    } else {
      for (int dz = -1; dz <= 1; dz++)
        for (int dx = -1; dx <= 1; dx++) {
          const size_t o = size_t(int(c) + dz * N + dx);
          if (wetAt(o)) sum += level[o], n += 1;
        }
    }
    if (n <= 0) continue;
    lv[c] = sum / n;
    if (rivers_ && gRiverCalm) {
      // (Come to the channel's own level by the edge, where the painted water carries on from it.)
      const float px = x0_ + (float(xx) + 0.5f) * dx_, pz = z0_ + (float(zz) + 0.5f) * dx_;
      const float in = std::clamp((out.half - std::max(std::fabs(px - out.x), std::fabs(pz - out.z))) / 8, 0.0f, 1.0f);
      lv[c] = even_[c] + (lv[c] - even_[c]) * in * in * (3 - 2 * in);
    }
  }
  auto vert = [&](size_t c) {
    if (id[c] != UINT32_MAX) return id[c];
    StreamVertex v{};
    const int xx = int(c % size_t(N)), zz = int(c / size_t(N));
    v.pos[0] = x0_ + (float(xx) + 0.5f) * dx_, v.pos[1] = lv[c], v.pos[2] = z0_ + (float(zz) + 0.5f) * dx_;
    auto tilt = [&](size_t a, size_t b) {
      const float la = lv[a] == kNone ? lv[c] : lv[a], lb = lv[b] == kNone ? lv[c] : lv[b];
      return std::clamp((lb - la) / (2 * dx_), -1.0f, 1.0f);
    };
    const size_t from = wetAt(c) ? c : [&] {
      for (size_t o : {c - 1, c + 1, c - size_t(N), c + size_t(N)})
        if (wetAt(o)) return o;
      return c;
    }();
    v.nrm[0] = tilt(c - 1, c + 1), v.nrm[1] = kStreamMark + std::min(f_[from], 1.0f), v.nrm[2] = tilt(c - size_t(N), c + size_t(N));
    const Color k = in_[from] ? tint_[from] : tint_[c];
    v.col[0] = k.r, v.col[1] = k.g, v.col[2] = k.b, v.col[3] = 255;
    v.uv[0] = toHalf(0.5f * (u_[from] + u_[from + 1])), v.uv[1] = toHalf(0.5f * (w_[from] + w_[from + size_t(N)]));
    id[c] = uint32_t(out.verts.size());
    out.verts.push_back(v);
    return id[c];
  };
  for (const Cell& at : near_) {
    const int xx = at.x, zz = at.z;
    if (xx < xa || xx >= xb || zz < za || zz >= zb) continue;
    const size_t c = size_t(zz * N + xx), q[4] = {c, c + size_t(N), c + size_t(N) + 1, c + 1};
    bool ok = false, all = true;
    for (size_t k : q) ok |= wetAt(k), all &= lv[k] != kNone;
    if (!ok || !all) continue;
    uint32_t v[4];
    for (int k = 0; k < 4; k++) v[k] = vert(q[k]);
    out.index.insert(out.index.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
  }
  for (const Cell& at : near_) lv[size_t(at.z * N + at.x)] = kNone, id[size_t(at.z * N + at.x)] = UINT32_MAX;
}

bool StreamSim::at(float x, float z, At* out) const {
  if (!wet_) return false;
  const int cx = int(std::floor((x - x0_) / dx_)), cz = int(std::floor((z - z0_) / dx_));
  if (cx < 1 || cz < 1 || cx >= N - 1 || cz >= N - 1) return false;
  const size_t c = size_t(cz * N + cx);
  if (!in_[c]) return false;
  *out = {e_[c], h_[c], 0.5f * (u_[c] + u_[c + 1]), 0.5f * (w_[c] + w_[c + size_t(N)]), f_[c], de_[c], b_[c]};
  return true;
}

void StreamWater::work() {
  std::unique_lock<std::mutex> l(m_);
  for (;;) {
    cv_.wait(l, [&] { return busy_ || quit_; });
    if (quit_) return;
    l.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    if (sim_.follow(*st_, at_)) sim_.run(dt_, push_.data(), int(push_.size()));
    sim_.surface(made_, at_.x, at_.z, sim_.reach());
    ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    l.lock();
    busy_ = false, fresh_ = true;
    cv_.notify_all();
  }
}

bool StreamWater::working() {
  std::lock_guard<std::mutex> l(m_);
  return busy_;
}

void StreamWater::wait() {
  std::unique_lock<std::mutex> l(m_);
  cv_.wait(l, [&] { return !busy_; });
}

void StreamWater::update(const Stage& st, Vector3 ahead, const StreamPush* push, int pushes, float dt) {
  if (!st.terrain || !sim_.mine(*st.terrain) || st.terrain->frozen) {
    clear();
    return;
  }
  if (!thread_.joinable()) thread_ = std::thread([this] { work(); });
  // Never waited for: while it's still on the last one, this frame draws
  // that before it again. (The Xbox's took longer than a frame, and held
  // the game to 21 a second.)
  owed_ = std::min(owed_ + dt, kMostAtOnce);
  const bool late = working();
  asked_++, drew_ += !late && fresh_;
  if (late) return;
  if (fresh_) std::swap(shown_, made_);
  fresh_ = false;
  st_ = &st, at_ = ahead, dt_ = owed_, owed_ = 0;
  push_.assign(push, push + pushes);
  {
    std::lock_guard<std::mutex> l(m_);
    busy_ = true;
  }
  cv_.notify_all();
}

void StreamWater::settle(const Stage& st, Vector3 ahead, float seconds) {
  if (thread_.joinable()) wait();
  fresh_ = false, shown_ = {};
  if (!st.terrain || !sim_.mine(*st.terrain) || st.terrain->frozen) {
    clear();
    return;
  }
  // (Twice in one place, as a shot's warm-up does: settled already.)
  const float x0 = sim_.minX(), z0 = sim_.minZ();
  const bool had = sim_.any() && sim_.of() == &st;
  if (sim_.follow(st, ahead) && !(had && sim_.minX() == x0 && sim_.minZ() == z0)) sim_.run(seconds), sim_.drawAsIs();
  sim_.surface(shown_, ahead.x, ahead.z, sim_.reach());
}

void StreamWater::clear() {
  if (thread_.joinable()) wait();
  sim_.clear();
  shown_ = {}, made_ = {}, fresh_ = false, owed_ = 0;
}

void StreamWater::stop() {
  if (!thread_.joinable()) return;
  wait();
  {
    std::lock_guard<std::mutex> l(m_);
    quit_ = true;
  }
  cv_.notify_all();
  thread_.join();
}

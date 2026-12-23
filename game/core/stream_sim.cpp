#include "stream_sim.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>

#include "biome.h"
#include "stage.h"

bool gStreams = true;

namespace {

constexpr float kG = 9.81f;
constexpr int N = StreamSim::kN;
constexpr float kDx = StreamSim::kDx;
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

// van Leer's limiter: half the slope to add going downstream, none at a peak.
inline float half(float a, float b) { return a * b > 0 ? a * b / (a + b) : 0.0f; }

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

}  // namespace

// What a channel carries, and how it runs at each of its points. The flow:
// what its slope near the rider's way gives a stony stream (Manning's
// formula, n 0.05), what all but a quarter of its points there could each
// carry (at the middle of them, the narrow and the level ones backed up a
// hand's breadth over their stones).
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
    const float v = std::clamp(std::pow(deep[i] * 0.7f, 0.667f) * std::sqrt(std::max(fall[i], 0.002f)) / 0.05f, 0.35f, 1.4f);
    would.push_back(area[i] * v);
    if (t.roadDistAt(ch.pts[i].x, ch.pts[i].z) < 25 && (ch.group.empty() || ch.group[i] == 0)) near.push_back(would.back());
  }
  std::vector<float>& of = near.empty() ? would : near;
  if (of.empty()) return;
  std::nth_element(of.begin(), of.begin() + long(of.size() / 4), of.end());
  fl.q = of[of.size() / 4];
  fl.v.resize(n), fl.drag.resize(n);
  for (size_t i = 0; i < n; i++) {
    fl.v[i] = std::clamp(fl.q / area[i], 0.05f, 2.5f);
    // (Three fifths of it: the stones in the way do the rest.)
    fl.drag[i] = std::clamp(0.6f * kG * fall[i] * deep[i] / (fl.v[i] * fl.v[i]), 0.015f, 1.0f);
  }
}

bool StreamSim::follow(const Stage& st, Vector3 focus) {
  constexpr int kSnap = 32;  // cells: the window moves 3.2 m at a time
  const float snap = kSnap * kDx;
  const bool anew = stage_ != &st || stageIndex_ != st.index || in_.empty();
  if (anew) {
    stage_ = &st, stageIndex_ = st.index;
    flows_.assign(st.terrain->channels().size(), {});
    in_.assign(kCells, 0), tint_.assign(kCells, Color{});
    for (auto* v : {&b_, &e_, &h_, &f_, &de_, &du_, &dw_, &cd_, &ez_, &u_, &w_, &qu_, &qw_, &u2_, &w2_, &f2_}) v->assign(kCells, 0.0f);
  }
  const float cx = x0_ + kSpan / 2, cz = z0_ + kSpan / 2;
  if (!anew && std::fabs(focus.x - cx) < snap * 0.75f && std::fabs(focus.z - cz) < snap * 0.75f) return wet_ > 0;
  const float nx = std::floor((focus.x - kSpan / 2) / snap + 0.5f) * snap, nz = std::floor((focus.z - kSpan / 2) / snap + 0.5f) * snap;
  const int sx = anew ? N : int(std::lround((nx - x0_) / kDx)), sz = anew ? N : int(std::lround((nz - z0_) / kDx));
  x0_ = nx, z0_ = nz;
  // What the window still covers keeps its water.
  std::vector<uint8_t> kept(kCells, 0);
  if (std::abs(sx) < N && std::abs(sz) < N) {
    auto shift = [&](auto& v) {
      auto old = v;
      for (int z = std::max(0, -sz); z < std::min(N, N - sz); z++)
        for (int x = std::max(0, -sx); x < std::min(N, N - sx); x++) v[size_t(z * N + x)] = old[size_t((z + sz) * N + x + sx)];
    };
    for (auto* v : {&b_, &e_, &f_, &u_, &w_}) shift(*v);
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
  const float x1 = x0_ + kSpan, z1 = z0_ + kSpan;
  std::fill(in_.begin(), in_.end(), uint8_t(0));
  std::vector<float> edge(kCells, FLT_MAX);  // how far outside its water's edge each is, of the nearest channel
  const std::vector<Terrain::Channel>& chans = t.channels();
  for (size_t k = 0; k < chans.size(); k++) {
    const Terrain::Channel& ch = chans[k];
    const size_t n = ch.pts.size();
    for (size_t i = 0; i + 1 < n; i++) {
      const Vector3 p = ch.pts[i], q = ch.pts[i + 1];
      const float out = 0.55f, R = std::max(ch.half[i], ch.half[i + 1]) + out;
      if (std::max(p.x, q.x) + R < x0_ || std::min(p.x, q.x) - R > x1 || std::max(p.z, q.z) + R < z0_ || std::min(p.z, q.z) - R > z1) continue;
      learn(st, k);
      const Flow& fl = flows_[k];
      if (fl.v.empty()) break;
      const float ex = q.x - p.x, ez = q.z - p.z, l2 = std::max(ex * ex + ez * ez, 1e-6f), l = std::sqrt(l2);
      // (Never the window's outermost squares: every one worked out has neighbours.)
      const int xa = std::max(2, int((std::min(p.x, q.x) - R - x0_) / kDx)), xb = std::min(N - 3, int((std::max(p.x, q.x) + R - x0_) / kDx) + 1);
      const int za = std::max(2, int((std::min(p.z, q.z) - R - z0_) / kDx)), zb = std::min(N - 3, int((std::max(p.z, q.z) + R - z0_) / kDx) + 1);
      for (int z = za; z <= zb; z++)
        for (int x = xa; x <= xb; x++) {
          const float px = x0_ + (float(x) + 0.5f) * kDx, pz = z0_ + (float(z) + 0.5f) * kDx;
          const float s = std::clamp(((px - p.x) * ex + (pz - p.z) * ez) / l2, 0.0f, 1.0f);
          const float d = std::hypot(p.x + ex * s - px, p.z + ez * s - pz);
          const float H = ch.half[i] + (ch.half[i + 1] - ch.half[i]) * s;
          const size_t c = size_t(z * N + x);
          if (d - H > out || d - H >= edge[c]) continue;
          edge[c] = d - H;
          in_[c] = 1;
          de_[c] = p.y + (q.y - p.y) * s;
          const float v = (fl.v[i] + (fl.v[i + 1] - fl.v[i]) * s) * 1.3f * (1 - 0.75f * std::min(1.0f, (d / std::max(H, 0.1f)) * (d / std::max(H, 0.1f))));
          du_[c] = v * ex / l, dw_[c] = v * ez / l;
          cd_[c] = fl.drag[i] + (fl.drag[i + 1] - fl.drag[i]) * s;
          const float in = std::min({px - x0_, x1 - px, pz - z0_, z1 - pz});
          const float fromEnd = std::min((float(i) + s) * l, (float(n - 2 - i) + 1 - s) * l);
          ez_[c] = std::max(1 - ramp(0.3f, kEase, in), 1 - ramp(0.3f, 1.5f, fromEnd));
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
      const float px = x0_ + (float(c % size_t(N)) + 0.5f) * kDx, pz = z0_ + (float(c / size_t(N)) + 0.5f) * kDx;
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
        v[j].x = (v[j].x - x0_) / kDx - 0.5f, v[j].z = (v[j].z - z0_) / kDx - 0.5f;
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
  for (size_t c = 0; c < kCells; c++) {
    if (!in_[c]) continue;
    wet_++;
    tint_[c] = water;
    if (!kept[c]) {
      e_[c] = std::max(de_[c], b_[c]);
      const bool dry = e_[c] - b_[c] < kDry;
      u_[c] = in_[c - 1] && !dry ? du_[c] : 0.0f, w_[c] = in_[c - size_t(N)] && !dry ? dw_[c] : 0.0f, f_[c] = 0;
    }
    e_[c] = std::max(e_[c], b_[c]);
    h_[c] = e_[c] - b_[c];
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
}

// One step of the shallow water equations: velocities on the squares'
// sides, levels in their middles (Stelling and Duinmeijer 2003: momentum
// kept, so a fast shallow run breaks into slow deep water as it should,
// and dry squares wet and dry without fuss).
void StreamSim::step(float dt, const StreamPush* push, int pushes) {
  const float *b = b_.data(), *u = u_.data(), *w = w_.data(), *cd = cd_.data();
  float *e = e_.data(), *h = h_.data(), *qu = qu_.data(), *qw = qw_.data(), *u2 = u2_.data(), *w2 = w2_.data();
  const uint8_t* in = in_.data();
  const float g = kG * dt / kDx, idx = dt / kDx, most = 0.22f * kDx / dt;
  // The flow through each side: the depth coming from upstream, over the higher bed.
  for (const Span& s : rows_)
    for (int i = s.z * N + s.a; i < s.z * N + s.b; i++) {
      auto through = [&](int o, float v) {
        if (!in[o]) return 0.0f;
        const float up = v > 0 ? e[o] : v < 0 ? e[i] : std::max(e[o], e[i]), hu = v > 0 ? h[o] : h[i];
        const float d = std::max(0.0f, up - std::max(b[o], b[i]));
        return std::clamp(d * v, -most * hu, most * hu);
      };
      qu[i] = through(i - 1, u[i]), qw[i] = through(i - N, w[i]);
    }
  // How each side's water speeds up: carried by the flow, pushed by the slope of the level, held by the bed.
  for (const Span& s : rows_)
    for (int i = s.z * N + s.a; i < s.z * N + s.b; i++) {
      auto side = [&](const float* v, const float* q, const float* p, int o, int O) {
        // v through this side (from square i - o to i), q its flow; p the
        // flow across it; o, O: a square along v, and across it.
        const int l = i - o;
        if (!in[l]) return 0.0f;
        const float top = std::max(e[l], e[i]) - std::max(b[l], b[i]);
        if (top <= kDry) return 0.0f;
        const float hb = std::max(0.5f * (h[l] + h[i]), 0.02f), vi = v[i];
        const float q1 = 0.5f * (q[i] + q[i + o]), q0 = 0.5f * (q[l] + q[i]);
        const float p1 = 0.5f * (p[l + O] + p[i + O]), p0 = 0.5f * (p[l] + p[i]);
        const float a0 = vi - v[l], a1 = v[i + o] - vi, c0 = vi - v[i - O], c1 = v[i + O] - vi;
        // (Each term is the difference from vi of the speed the flow brings, second order, limited.)
        const float s1 = q1 >= 0 ? half(a0, a1) : a1 - half(a1, v[i + 2 * o] - v[i + o]);
        const float s0 = q0 >= 0 ? -a0 + half(v[l] - v[l - o], a0) : -half(a0, a1);
        const float r1 = p1 >= 0 ? half(c0, c1) : c1 - half(c1, v[i + 2 * O] - v[i + O]);
        const float r0 = p0 >= 0 ? -c0 + half(v[i - O] - v[i - 2 * O], c0) : -half(c0, c1);
        const float carried = (q1 * s1 - q0 * s0 + p1 * r1 - p0 * r0) / hb;
        const float across = 0.25f * (std::fabs(p[l]) + std::fabs(p[i]) + std::fabs(p[l + O]) + std::fabs(p[i + O])) / hb;
        const float fast = std::sqrt(vi * vi + across * across);
        const float to = (vi - idx * carried - g * (e[i] - e[l])) / (1 + dt * 0.5f * (cd[l] + cd[i]) * fast / hb);
        return std::clamp(to, -4.0f, 4.0f);
      };
      u2[i] = side(u, qu, qw, 1, N), w2[i] = side(w, qw, qu, N, 1);
    }
  // The wheels: the water they're in goes with them, some of it.
  for (int k = 0; k < pushes; k++) {
    const StreamPush& p = push[k];
    const int R = int(std::ceil(p.r / kDx)) + 1, cx = int((p.p.x - x0_) / kDx), cz = int((p.p.z - z0_) / kDx);
    if (cx < R + 3 || cz < R + 3 || cx > N - R - 4 || cz > N - R - 4) continue;
    for (int z = cz - R; z <= cz + R; z++)
      for (int x = cx - R; x <= cx + R; x++) {
        const int i = z * N + x;
        if (!in[i] || h[i] < kDry || p.p.y > e[i]) continue;  // (not from up on a bridge)
        const float d = std::hypot(x0_ + (float(x) + 0.5f) * kDx - p.p.x, z0_ + (float(z) + 0.5f) * kDx - p.p.z);
        const float share = 0.4f * std::max(0.0f, 1 - d / (p.r + kDx)) * std::min(1.0f, dt * 60);
        if (in[i - 1]) u2[i] += (std::clamp(p.v.x, -2.2f, 2.2f) - u2[i]) * share;
        if (in[i - N]) w2[i] += (std::clamp(p.v.z, -2.2f, 2.2f) - w2[i]) * share;
      }
  }
  u_.swap(u2_), w_.swap(w2_);
  u = u_.data(), w = w_.data();
  for (const Span& s : rows_)
    for (int i = s.z * N + s.a; i < s.z * N + s.b; i++) {
      auto through = [&](int o, float v) {
        if (!in[o]) return 0.0f;
        const float d = std::max(0.0f, (v > 0 ? e[o] : e[i]) - std::max(b[o], b[i])), hu = v > 0 ? h[o] : h[i];
        return std::clamp(d * v, -most * hu, most * hu);
      };
      qu[i] = through(i - 1, u[i]), qw[i] = through(i - N, w[i]);
    }
  // The levels, and the foam: made where the flow runs together and breaks
  // (fast into slow), carried off with it, gone in a second or two.
  const float *f = f_.data(), *du = du_.data(), *dw = dw_.data(), *de = de_.data(), *ez = ez_.data();
  float* f2 = f2_.data();
  const float fade = std::exp(-dt / 0.9f);
  for (const Span& s : rows_)
    for (int i = s.z * N + s.a; i < s.z * N + s.b; i++) {
      const float in1 = qu[i] - qu[i + 1] + qw[i] - qw[i + N];
      const float cu = 0.5f * (u[i] + u[i + 1]), cw = 0.5f * (w[i] + w[i + N]);
      // (Foam: from where the water here has come.)
      const float bx = std::clamp(-cu * idx, -0.999f, 0.999f), bz = std::clamp(-cw * idx, -0.999f, 0.999f);
      const int ox = bx < 0 ? -1 : 1, oz = bz < 0 ? -N : N;
      const float ax = std::fabs(bx), az = std::fabs(bz);
      const float came = (f[i] * (1 - ax) + f[i + ox] * ax) * (1 - az) + (f[i + oz] * (1 - ax) + f[i + oz + ox] * ax) * az;
      const float shut = (u[i] - u[i + 1] + w[i] - w[i + N]) / kDx;  // how fast it runs together (1/s)
      const float fast = std::sqrt(cu * cu + cw * cw);
      const float made = std::max(0.0f, shut - 2.5f) * std::min(1.0f, fast / 0.8f) * ramp(0.01f, 0.04f, h[i]);
      f2[i] = h[i] > kDry ? std::min(1.0f, came * fade + made * dt * 1.3f) : 0.0f;
      h[i] = std::max(0.0f, h[i] + idx * in1);
      e[i] = b[i] + h[i];
    }
  f_.swap(f2_);
  // Water seeps in under the stones where a reach has run low, and away
  // where it stands well too high, so the channel stays filled about as it
  // was cut however its stones happen to dam it. (A few centimetres
  // either way are the stream's own business.)
  const float seep = 1 - std::exp(-dt / 1.2f);
  for (const Span& s : rows_)
    for (int i = s.z * N + s.a; i < s.z * N + s.b; i++) {
      if (b[i] >= de[i]) continue;
      const float off = de[i] - e[i], by = off > 0.06f ? off - 0.06f : off < -0.04f ? off + 0.04f : 0.0f;
      h[i] = std::max(0.0f, h[i] + by * seep), e[i] = b[i] + h[i];
    }
  // Eased to the channel's own at the edges and ends.
  for (const Span& s : rows_)
    for (int i = s.z * N + s.a; i < s.z * N + s.b; i++) {
      if (ez[i] <= 0) continue;
      const float k = 1 - std::exp(-dt * 10 * ez[i]);
      e[i] = std::max(b[i], e[i] + (de[i] - e[i]) * k), h[i] = e[i] - b[i];
      if (h[i] < kDry) continue;
      if (in[i - 1]) u_[size_t(i)] += (du[i] - u[i]) * k;
      if (in[i - N]) w_[size_t(i)] += (dw[i] - w[i]) * k;
    }
}

void StreamSim::run(float dt, const StreamPush* push, int pushes) {
  if (!wet_ || dt <= 0) return;
  const int n = std::max(1, int(std::ceil(dt / kStep - 1e-3f)));
  const float each = dt / float(n);
  std::vector<StreamPush> at(push, push + pushes);
  for (int k = 0; k < n; k++) {
    // (The wheels where they were at each step, up to where they are now.)
    for (int j = 0; j < pushes; j++) at[size_t(j)].p = Vector3Subtract(push[j].p, Vector3Scale(push[j].v, dt - each * float(k + 1)));
    step(each, at.data(), pushes);
  }
}

void StreamSim::surface(StreamSurface& out, float x, float z, float half) const {
  out.verts.clear(), out.index.clear();
  const float room = kSpan / 2 - 0.4f;
  const float mx = x0_ + kSpan / 2, mz = z0_ + kSpan / 2;
  out.x = std::clamp(x, mx - room + half, mx + room - half), out.z = std::clamp(z, mz - room + half, mz + room - half), out.half = half;
  if (half > room) out.x = mx, out.z = mz, out.half = room;
  if (!wet_) return;
  // Each square's level; where it's dry, its wet neighbours', so the sheet
  // runs on into the bank and the stones and meets them at the water's
  // line, not in steps a square wide.
  static thread_local std::vector<float> lv;
  static thread_local std::vector<uint32_t> id;
  constexpr float kNone = -FLT_MAX;
  lv.assign(kCells, kNone), id.assign(kCells, UINT32_MAX);
  const int xa = std::max(2, int((out.x - out.half - x0_) / kDx) - 1), xb = std::min(N - 3, int((out.x + out.half - x0_) / kDx) + 1);
  const int za = std::max(2, int((out.z - out.half - z0_) / kDx) - 1), zb = std::min(N - 3, int((out.z + out.half - z0_) / kDx) + 1);
  auto wetAt = [&](size_t c) { return in_[c] && h_[c] > kDry; };
  for (int zz = za; zz <= zb; zz++)
    for (int xx = xa; xx <= xb; xx++) {
      const size_t c = size_t(zz * N + xx);
      float sum = 0, n = 0;
      if (wetAt(c)) {
        // (A little smoothed: a step's own chatter from square to square isn't a wave.)
        sum = 4 * e_[c], n = 4;
        for (size_t o : {c - 1, c + 1, c - size_t(N), c + size_t(N)})
          if (wetAt(o)) sum += e_[o], n += 1;
      } else {
        for (int dz = -1; dz <= 1; dz++)
          for (int dx = -1; dx <= 1; dx++) {
            const size_t o = size_t(int(c) + dz * N + dx);
            if (wetAt(o)) sum += e_[o], n += 1;
          }
      }
      if (n > 0) lv[c] = sum / n;
    }
  auto vert = [&](size_t c) {
    if (id[c] != UINT32_MAX) return id[c];
    StreamVertex v{};
    const int xx = int(c % size_t(N)), zz = int(c / size_t(N));
    v.pos[0] = x0_ + (float(xx) + 0.5f) * kDx, v.pos[1] = lv[c], v.pos[2] = z0_ + (float(zz) + 0.5f) * kDx;
    auto tilt = [&](size_t a, size_t b) {
      const float la = lv[a] == kNone ? lv[c] : lv[a], lb = lv[b] == kNone ? lv[c] : lv[b];
      return std::clamp((lb - la) / (2 * kDx), -1.0f, 1.0f);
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
  for (int zz = za; zz < zb; zz++)
    for (int xx = xa; xx < xb; xx++) {
      const size_t c = size_t(zz * N + xx), q[4] = {c, c + size_t(N), c + size_t(N) + 1, c + 1};
      bool ok = false, all = true;
      for (size_t k : q) ok |= wetAt(k), all &= lv[k] != kNone;
      if (!ok || !all) continue;
      uint32_t v[4];
      for (int k = 0; k < 4; k++) v[k] = vert(q[k]);
      out.index.insert(out.index.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
    }
}

bool StreamSim::at(float x, float z, At* out) const {
  if (!wet_) return false;
  const int cx = int(std::floor((x - x0_) / kDx)), cz = int(std::floor((z - z0_) / kDx));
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
    sim_.surface(made_, at_.x, at_.z, StreamSim::kSpan / 2 - 2.8f);
    ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    l.lock();
    busy_ = false, fresh_ = true;
    cv_.notify_all();
  }
}

void StreamWater::wait() {
  std::unique_lock<std::mutex> l(m_);
  cv_.wait(l, [&] { return !busy_; });
}

void StreamWater::update(const Stage& st, Vector3 ahead, const StreamPush* push, int pushes, float dt) {
  if (!st.terrain || st.terrain->channels().empty() || st.terrain->frozen) {
    clear();
    return;
  }
  if (!thread_.joinable()) thread_ = std::thread([this] { work(); });
  wait();
  if (fresh_) std::swap(shown_, made_);
  fresh_ = false;
  st_ = &st, at_ = ahead, dt_ = std::min(dt, 0.05f);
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
  if (!st.terrain || st.terrain->channels().empty() || st.terrain->frozen) {
    clear();
    return;
  }
  // (Twice in one place, as a shot's warm-up does: settled already.)
  const float x0 = sim_.minX(), z0 = sim_.minZ();
  const bool had = sim_.any() && sim_.of() == &st;
  if (sim_.follow(st, ahead) && !(had && sim_.minX() == x0 && sim_.minZ() == z0)) sim_.run(seconds);
  sim_.surface(shown_, ahead.x, ahead.z, StreamSim::kSpan / 2 - 2.8f);
}

void StreamWater::clear() {
  if (thread_.joinable()) wait();
  sim_.clear();
  shown_ = {}, made_ = {}, fresh_ = false;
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

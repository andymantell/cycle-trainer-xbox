// The streams worked out (core/stream_sim.h), on the game's own land.
#include <map>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <thread>

#include "biome.h"
#include "meshes.h"
#include "stage.h"
#include "stream_sim.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      failures++;                                      \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

namespace {

std::unique_ptr<Stage> stageIn(BiomeId b, unsigned seed) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = 1;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

// The stream nearest the trail, and where: the first that comes within
// `off` of it with the trail no more than `under` over its water.
bool findStream(const Stage& st, float off, float under, Vector3* p, float* s) {
  for (const Terrain::Channel& ch : st.terrain->channels())
    for (size_t i = 6; i + 6 < ch.pts.size(); i++) {
      const Vector3 q = ch.pts[i];
      const float at = st.terrain->roadSAt(q.x, q.z);
      const Vector3 r = st.road.at(at).pos;
      if (std::hypot(r.x - q.x, r.z - q.z) > off || r.y - q.y > under) continue;
      *p = q, *s = at;
      return true;
    }
  return false;
}

struct Sums {
  int wet = 0;
  double off = 0, speed = 0, down = 0;
  float fastest = 0, deepest = 0;
  bool sane = true;
};
Sums sums(const StreamSim& sim) {
  Sums t;
  for (float z = sim.minZ() + 2; z < sim.minZ() + StreamSim::kSpan - 2; z += StreamSim::kDx)
    for (float x = sim.minX() + 2; x < sim.minX() + StreamSim::kSpan - 2; x += StreamSim::kDx) {
      StreamSim::At a;
      if (!sim.at(x, z, &a) || a.depth < 0.01f) continue;
      const float v = std::hypot(a.u, a.w);
      t.sane &= std::isfinite(a.level) && std::isfinite(v) && a.foam >= 0 && a.foam <= 1;
      t.wet++, t.off += std::fabs(a.level - a.design), t.speed += v;
      t.fastest = std::max(t.fastest, v), t.deepest = std::max(t.deepest, a.depth);
    }
  return t;
}

void testRuns() {
  // A moor's stream under its bridge: after a minute it still runs, about
  // at the level its channel was cut for, and nothing has blown up.
  auto st = stageIn(BiomeId::Moor, 4);
  Vector3 p;
  float s;
  if (!findStream(*st, 3, 30, &p, &s)) {
    CHECK(false, "no stream on the moor");
    return;
  }
  StreamSim sim;
  CHECK(sim.follow(*st, p), "the window has the stream in it");
  const Sums a = sums(sim);
  sim.run(60);
  const Sums b = sums(sim);
  std::printf("moor stream: %d squares wet, %.3f m off its level, %.2f m/s (most %.2f), deepest %.2f m\n", b.wet, b.off / b.wet, b.speed / b.wet, b.fastest, b.deepest);
  CHECK(b.sane, "every number is one");
  CHECK(b.wet > a.wet * 7 / 10, "it hasn't run dry: %d squares of %d", b.wet, a.wet);
  CHECK(b.off / b.wet < 0.15, "it keeps about its channel's level: %.3f m off", b.off / b.wet);
  CHECK(b.speed / b.wet > 0.3 && b.fastest < 4, "it runs: %.2f m/s, most %.2f", b.speed / b.wet, b.fastest);

  // The stones hold it up: the water's higher just upstream of those that
  // stand out of it than just downstream.
  double up = 0;
  int stones = 0;
  for (const Scenery::Wading& w : st->scenery.wading) {
    StreamSim::At c, u, d;
    // (Any of it dry and over the water's level: not always the middle of the model.)
    bool out = false;
    for (int k = 0; k < 25; k++)
      out |= sim.at(w.m.m12 + 0.25f * w.reach * float(k % 5 - 2), w.m.m14 + 0.25f * w.reach * float(k / 5 - 2), &c) && c.depth < 0.004f && c.bed > c.design;
    if (!out) continue;
    float vx = 0, vz = 0;
    for (int k = 0; k < 8; k++)
      if (StreamSim::At r; sim.at(w.m.m12 + 0.9f * w.reach * std::cos(k * 0.785f), w.m.m14 + 0.9f * w.reach * std::sin(k * 0.785f), &r)) vx += r.u * r.depth, vz += r.w * r.depth;
    const float v = std::hypot(vx, vz), far = 0.6f * w.reach + 0.1f;
    if (v < 0.02f) continue;
    vx *= far / v, vz *= far / v;
    if (!sim.at(w.m.m12 - vx, w.m.m14 - vz, &u) || !sim.at(w.m.m12 + vx, w.m.m14 + vz, &d) || u.depth < 0.02f || d.depth < 0.02f) continue;
    up += (u.level - u.design) - (d.level - d.design), stones++;
  }
  std::printf("  %d stones stand in it: the water %.1f cm higher above them than below\n", stones, stones ? 100 * up / stones : 0.0);
  CHECK(stones >= 5, "stones stand in the stream: %d", stones);
  CHECK(stones && up / stones > 0.01, "it backs up behind them: %.3f m", up / std::max(stones, 1));

  // Its surface: whole, within the square asked for, and wound to face up.
  StreamSurface f;
  sim.surface(f, p.x, p.z, 10);
  CHECK(f.verts.size() > 500 && f.index.size() % 3 == 0 && f.index.size() > f.verts.size(), "a surface: %zu corners, %zu indices", f.verts.size(), f.index.size());
  bool in = true;
  for (uint32_t i : f.index) in &= i < f.verts.size();
  for (const StreamVertex& v : f.verts) in &= v.nrm[1] >= kStreamMark && v.nrm[1] <= kStreamMark + 1 && std::fabs(v.pos[0] - f.x) < f.half + 0.3f && std::fabs(v.pos[2] - f.z) < f.half + 0.3f;
  CHECK(in, "its corners are where they should be");

  // Moved on a few metres, the water it still covers is as it was.
  StreamSim::At was, is;
  const bool had = sim.at(p.x, p.z, &was);
  sim.follow(*st, {p.x + 5, p.y, p.z + 3});
  CHECK(had && sim.at(p.x, p.z, &is) && is.level == was.level && is.u == was.u && is.foam == was.foam, "the window moves, not the water");
}

void testRiver() {
  // A wide river, on squares of its own: its rapids run fast and shallow and
  // break white, its pools slow and deep; and it's in sight of the trail,
  // where the old ones lay hidden under their banks.
  std::unique_ptr<Stage> st;
  for (unsigned seed = 1; seed < 12 && (!st || st->terrain->form.rivers.empty()); seed++) st = stageIn(BiomeId::Moor, seed);
  const Terrain& t = *st->terrain;
  if (t.form.rivers.empty()) {
    CHECK(false, "no river on the moor");
    return;
  }
  const River& rv = t.form.rivers.front();
  StreamSim sim(true);
  CHECK(sim.mine(t) && StreamSim().mine(t), "a river and streams");
  int looks = 0, seen = 0;
  double fast = 0, slow = 0, white = 0, off = 0, deepFast = 0, deepSlow = 0;
  int nf = 0, ns = 0, n = 0;
  bool sane = true;
  for (float s = rv.from + 60; s < rv.to - 30; s += 90) {
    const Vector3 r = st->road.at(s).pos;
    Vector3 at{};
    float best = 1e9f;
    const Terrain::Channel* ch = nullptr;
    for (const Terrain::Channel& c : t.channels())
      for (const Vector3& q : c.pts)
        if (const float d = std::hypot(q.x - r.x, q.z - r.z); c.river && d < best) best = d, at = q, ch = &c;
    CHECK(ch && best < 45, "the river runs by the trail: %.0f m", best);
    if (!ch || !sim.follow(*st, at)) return;
    sim.run(25);
    for (size_t i = 0; i < ch->pts.size(); i++) {
      const float side = ch->half[i] * 0.5f;
      const Vector3 q = ch->pts[i], d = Vector3Normalize(Vector3Subtract(ch->pts[std::min(i + 1, ch->pts.size() - 1)], ch->pts[i ? i - 1 : 0]));
      for (float k : {-1.0f, 0.0f, 1.0f}) {
        StreamSim::At a;
        if (!sim.at(q.x - d.z * side * k, q.z + d.x * side * k, &a) || a.depth < 0.01f) continue;
        const float v = std::hypot(a.u, a.w);
        sane &= std::isfinite(v) && std::isfinite(a.level) && a.foam >= 0 && a.foam <= 1;
        off += std::fabs(a.level - a.design), n++;
        if (ch->rapid[i] > 0.9f) fast += v, white += a.foam, deepFast += a.depth, nf++;
        if (ch->rapid[i] < 0.05f) slow += v, deepSlow += a.depth, ns++;
      }
    }
    for (const Vector3& q : ch->pts) {
      const float far = std::hypot(q.x - r.x, q.z - r.z);
      if (far > 35) continue;
      bool clear = true;
      for (float f = 0.05f; f < 0.96f; f += 0.02f) {
        const Vector3 m = Vector3Lerp({r.x, r.y + 1.7f, r.z}, q, f);
        clear &= t.surfaceAt(m.x, m.z) < m.y;
      }
      looks++, seen += clear;
    }
  }
  std::printf("moor river: rapids %.2f m/s, %.2f m deep, foam %.2f; pools %.2f m/s, %.2f m; %.3f m off its level; seen from the trail in %d of %d looks\n", fast / std::max(nf, 1),
              deepFast / std::max(nf, 1), white / std::max(nf, 1), slow / std::max(ns, 1), deepSlow / std::max(ns, 1), off / std::max(n, 1), seen, looks);
  CHECK(sane, "every number is one");
  CHECK(nf > 20 && ns > 40, "rapids and pools: %d, %d", nf, ns);
  CHECK(fast / nf > 1.5 * slow / ns, "the rapids are the faster");
  CHECK(deepSlow / ns > 1.5 * deepFast / nf, "the pools are the deeper");
  CHECK(white / nf > 0.02, "they break");
  CHECK(off / n < 0.2, "it keeps about its level: %.3f m off", off / n);
  CHECK(seen > looks / 2, "seen from the trail: %d of %d", seen, looks);
}

// Every stone the water runs round is drawn, and full size from close to:
// one shrunk as if it were far off (detail.hlsli detailStand) left a square
// hole in the water with nothing in it.
void testStonesWhole() {
  for (BiomeId b : {BiomeId::Moor, BiomeId::Autumn}) {
    auto st = stageIn(b, b == BiomeId::Moor ? 2 : 11);
    std::map<std::pair<int, int>, float> rank;  // by where they stand, in centimetres
    for (const DetailBlock& k : st->scenery.detail.blocks)
      for (size_t i = 0; i < k.inst.pos.size(); i++) rank[{int(std::lround(k.inst.pos[i].x * 100)), int(std::lround(k.inst.pos[i].z * 100))}] = k.inst.col[i].g / 255.0f;
    int stones = 0, drawn = 0, whole = 0;
    for (const Scenery::Wading& w : st->scenery.wading) {
      auto it = rank.find({int(std::lround(w.m.m12 * 100)), int(std::lround(w.m.m14 * 100))});
      stones++;
      if (it == rank.end()) continue;
      drawn++, whole += (1 - it->second) * 6 >= 1;
    }
    std::printf("stones in the water, %s: %d, %d drawn one by one, %d of those full size\n", biome(b).name, stones, drawn, whole);
    CHECK(drawn > 100, "only %d of %d stones drawn", drawn, stones);
    CHECK(whole == drawn, "%d of %d stones never drawn full size", drawn - whole, drawn);
  }
}

// No line across a river where one stretch of it is worked out after
// another: along its pools, each metre's water stands about as high as the next's.
void testNoLine() {
  auto st = stageIn(BiomeId::Moor, 2);
  const Terrain::Channel* ch = nullptr;
  for (const Terrain::Channel& c : st->terrain->channels())
    if (c.river && (!ch || c.pts.size() > ch->pts.size())) ch = &c;
  CHECK(ch, "a river in it");
  if (!ch) return;
  const size_t n = ch->pts.size();
  StreamSim sim(true);
  StreamSurface now;
  float worst = 0, at = 0;
  int looks = 0;
  for (int f = 0; f < 240; f++) {
    const Vector3 p = ch->pts[std::min(n / 3 + size_t(float(f) * 0.0336f * 7), n - 1)];  // (a point a metre)
    if (!sim.follow(*st, p)) break;
    if (f == 0) sim.run(20), sim.drawAsIs();
    sim.run(0.0336f);
    if (f % 8) continue;
    sim.surface(now, p.x, p.z, sim.reach());
    std::vector<double> sum(n, 0), count(n, 0);
    for (const StreamVertex& v : now.verts) {
      StreamSim::At a;
      if (!sim.at(v.pos[0], v.pos[2], &a) || a.depth < 0.25f) continue;
      size_t near = 0;
      float best = FLT_MAX;
      for (size_t i = 0; i < n; i++)
        if (const float d = std::hypot(ch->pts[i].x - v.pos[0], ch->pts[i].z - v.pos[2]); d < best) best = d, near = i;
      if (best < 0.7f * ch->half[near]) sum[near] += v.pos[1] - a.design, count[near] += 1;
    }
    for (size_t i = 7; i + 7 < n; i++) {
      bool pool = count[i] > 8 && count[i - 1] > 8;
      for (size_t k = i - 7; k < i + 7; k++) pool &= ch->rapid[k] < 0.05f;
      if (!pool) continue;
      looks++;
      const float step = float(std::fabs(sum[i] / count[i] - sum[i - 1] / count[i - 1]));
      if (step > worst) worst = step, at = float(f) * 0.0336f;
    }
  }
  std::printf("along the pools: the tallest line across %.1f mm in a metre, %.1f s in; %d looks\n", 1e3f * worst, at, looks);
  CHECK(looks > 100 && worst < 0.012f, "a line %.1f mm high across a pool", 1e3f * worst);
}

void testCalm() {
  // Ridden beside, a river's window moves on, and what comes into it finds
  // its level by sending waves all down the river: drawn, they are smoothed
  // away, and what the stones hold up is not.
  std::unique_ptr<Stage> st;
  for (unsigned seed = 1; seed < 12 && (!st || st->terrain->form.rivers.empty()); seed++) st = stageIn(BiomeId::Moor, seed);
  const Terrain& t = *st->terrain;
  if (t.form.rivers.empty()) return;
  const Terrain::Channel* ch = nullptr;
  for (const Terrain::Channel& c : t.channels())
    if (c.river && (!ch || c.pts.size() > ch->pts.size())) ch = &c;
  StreamSim sim(true);
  StreamSurface now, was;
  // How fast the water rises and falls (m/s), a mean over the corners drawn both times, beside that of the water worked out.
  double drawn = 0, worked = 0, stands = 0, up = 0;
  int n = 0;
  std::map<std::pair<int, int>, std::pair<float, float>> last;
  constexpr float kFrame = 0.0336f;
  const size_t from = ch->pts.size() / 3;
  for (int f = 0; f < 180; f++) {
    const Vector3 at = ch->pts[std::min(from + size_t(float(f) * kFrame * 7), ch->pts.size() - 1)];  // (a point a metre)
    if (!sim.follow(*st, at)) break;
    if (f == 0) sim.run(20), sim.drawAsIs();
    sim.run(kFrame);
    if (f % 6) continue;
    sim.surface(now, at.x, at.z, sim.reach());
    std::map<std::pair<int, int>, std::pair<float, float>> here;
    for (const StreamVertex& v : now.verts) {
      StreamSim::At a;
      if (!sim.at(v.pos[0], v.pos[2], &a) || a.depth < 0.1f) continue;
      if (std::max(std::fabs(v.pos[0] - now.x), std::fabs(v.pos[2] - now.z)) > now.half - 8) continue;  // (coming to the channel's own level by the edge)
      const std::pair<int, int> key{int(std::lround(v.pos[0] * 8)), int(std::lround(v.pos[2] * 8))};
      here[key] = {v.pos[1], a.level};
      const auto it = last.find(key);
      if (it == last.end()) continue;
      drawn += std::fabs(v.pos[1] - it->second.first), worked += std::fabs(a.level - it->second.second), n++;
      stands += std::fabs(a.level - a.design), up += std::fabs(v.pos[1] - a.design);
    }
    last.swap(here);
  }
  const double per = std::max(n, 1) * 6 * kFrame;
  std::printf("ridden beside: the river's water rises and falls %.1f mm/s, drawn %.1f; it stands %.1f cm off its level, drawn %.1f\n", 1e3 * worked / per, 1e3 * drawn / per,
              100 * stands / std::max(n, 1), 100 * up / std::max(n, 1));
  CHECK(n > 1000 && drawn < 0.5 * worked, "the window's waves aren't drawn: %.1f of %.1f mm/s", 1e3 * drawn / per, 1e3 * worked / per);
  CHECK(up > 0.6 * stands, "the water the stones hold up is: %.1f of %.1f cm", 100 * up / std::max(n, 1), 100 * stands / std::max(n, 1));
}

void testWheel() {
  // Through a ford: a wheel shoves the water about it, and it settles again;
  // one up on a bridge doesn't touch it.
  auto st = stageIn(BiomeId::Fjord, 5);
  Vector3 p;
  float s;
  if (!findStream(*st, 0.6f, 0.6f, &p, &s)) {
    CHECK(false, "no ford on the fjord's trail");
    return;
  }
  StreamSim calm, rode, over;
  for (StreamSim* m : {&calm, &rode, &over}) m->follow(*st, p), m->run(5);
  const Vector3 along = st->road.at(s).forward;
  auto differ = [&](const StreamSim& a) {
    float most = 0;
    for (float x = -2; x <= 2; x += 0.1f)
      for (float z = -2; z <= 2; z += 0.1f)
        if (StreamSim::At q, r; calm.at(p.x + x, p.z + z, &q) && a.at(p.x + x, p.z + z, &r)) most = std::max(most, std::fabs(q.level - r.level));
    return most;
  };
  for (int k = -10; k < 10; k++) {
    StreamPush w;
    w.p = Vector3Add(p, Vector3Scale(along, float(k) * 4 / 30.0f)), w.p.y = p.y - 0.12f, w.v = Vector3Scale(along, 4), w.r = 0.13f;
    calm.run(1 / 30.0f), rode.run(1 / 30.0f, &w, 1);
    w.p.y = p.y + 3;
    over.run(1 / 30.0f, &w, 1);
  }
  const float wake = differ(rode);
  std::printf("ford at %.0f m: a wheel at 4 m/s moves the water %.1f cm\n", s, wake * 100);
  CHECK(wake > 0.01f && wake < 0.5f, "a wheel's wake: %.3f m", wake);
  CHECK(differ(over) == 0, "not from a bridge");
}

void testThread() {
  // On its thread, over a stage that goes away: nothing of it is touched after clear().
  StreamWater w;
  auto st = stageIn(BiomeId::Moor, 4);
  Vector3 p;
  float s;
  if (!findStream(*st, 3, 30, &p, &s)) return;
  // No frame waits for it: ones in a rush after each other are gone in no
  // time (a run is milliseconds, the first of all tens), and it catches up.
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < 200; k++) w.update(*st, p, nullptr, 0, 1 / 30.0f);
  const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("200 frames' updates back to back: %.2f ms\n", ms);
  CHECK(ms < 100, "the frame waits for the water: %.1f ms for 200", ms);
  for (int k = 0; k < 500 && w.surface().index.empty(); k++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    w.update(*st, p, nullptr, 0, 1 / 30.0f);
  }
  CHECK(!w.surface().index.empty(), "a surface to draw");
  w.clear();
  st.reset();
  CHECK(w.surface().index.empty() && w.surface().half == 0, "none once cleared");
}

}  // namespace

int main() {
  preloadParts();
  testRuns();
  testRiver();
  testCalm();
  testNoLine();
  testStonesWhole();
  testWheel();
  testThread();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("stream sim: all passed\n");
  return failures ? 1 : 0;
}

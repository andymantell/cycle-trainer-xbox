#include "rut.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "material.h"
#include "meshes.h"
#include "noise.h"
#include "obstacle.h"
#include "scene.h"
#include "scenery.h"
#include "stage.h"
#include "trail_wear.h"
#include "wake.h"

bool gRuts = true;

namespace {

constexpr float kTyre = 0.03f;   // half the tyre's width where it presses (a 2.4" tyre)
constexpr float kWall = 0.022f;  // how far the wall leans out, foot to rim
// The tyre's lowest point stands this far over Road::at's height (Rider::
// pose, the mtb_wheel model): the rut's floor a little up into its knobs.
constexpr float kTyreFoot = 0.031f, kBite = 0.008f;
constexpr float kFade = 0.95f;   // the surface's edge eases into the land over this
constexpr float kEdge = 1.65f;   // and it is laid out to here either side

Color mixc(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto m = [&](unsigned char x, unsigned char y) { return (unsigned char)std::lround(float(x) + (float(y) - float(x)) * t); };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), 255};
}
float sstep(float a, float b, float x) {
  const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}

// A height over the land where the surface has eased in by `keep` (0: just under the land).
float eased(float ground, float over, float keep) { return ground - 0.03f * (1 - keep) + over * keep; }

// How wide the soft ground lies either side of the line before its edge.
float flatHalf(const RutGround& g) { return g.mud > 0 ? 0.26f + 0.3f * g.mud : 0.55f; }

}  // namespace

float groomedLip(float f, bool right) {
  // (3-10 cm, each side its own, coming and going: never two even lines.)
  const float r = right ? 1.0f : 0.0f;
  return std::max(0.02f, 0.11f + 0.08f * noise2(f / 5.3f, 12.5f + r, 87) + 0.03f * noise2(f / 1.4f, 14.5f + r, 88));
}

RutGround rutGround(const Stage& st, float s) {
  RutGround g;
  const Course& c = st.course;
  if (c.bike != Bike::Mtb || !st.terrain) return g;
  const Terrain& t = *st.terrain;
  const Biome& b = biome(c.biome);
  const RoadPoint rp = st.road.at(s);
  g.floor = rp.pos.y + kTyreFoot - RutTrail::kSettle - kBite;
  if (s < st.road.first() + 2 || s > st.road.last() - 2) return g;
  float a = 1;
  if (!b.snowy) {
    g.mud = t.mudAt(s);
    a = sstep(0.04f, 0.3f, g.mud);
    // (Not where water stands: the wheel splashes through that.)
    for (float d : {-1.0f, 0.0f, 1.0f})
      if (a > 0 && t.poolLevelAt(s + d) > -1e8f) a = 0;
  }
  if (a <= 0) return g;
  // Clear of the bridges, the obstacles (their own surfaces), the ways
  // round them, the fords and the dug earth, easing in.
  float clear = 1e9f;
  for (const Obstacle& o : c.obstacles) clear = std::min(clear, std::max({o.at - s, s - o.at - o.length, 0.0f}));
  for (const Bridge& br : t.form.bridges) clear = std::min(clear, std::max({br.from - s, s - br.to, 0.0f}));
  for (const Road::Way& w : st.road.ways) clear = std::min(clear, std::max({w.from - s, s - w.to, 0.0f}));
  // (And of a village's lane: tarmac, laid along the trail's own line, its
  // broken ends a couple of metres past it.)
  for (const Stretch& v : t.form.stretches)
    if (v.kind == Setting::Village) {
      float l0, l1;
      villageLane(v, &l0, &l1);
      clear = std::min(clear, std::max({l0 - 2.5f - s, s - l1 - 2.5f, 0.0f}));
    }
  a *= sstep(1.0f, 3.0f, clear);
  if (a > 0 && (std::fabs(t.earth().lift(s)) > 0.01f || t.onChannel(rp.pos.x, rp.pos.z))) a = 0;
  // (And where the riding line isn't on the trail's top, for whatever reason.)
  const float over = rp.pos.y - TyreTracks::trailTopAt(st, s);
  a *= 1 - sstep(0.06f, 0.1f, std::fabs(over - 0.03f));
  g.amount = a;
  // Deeper here, firmer there, a stretch at a time.
  const float firm = 0.75f + 0.45f * noise2(s / 6.5f, 3.5f, 1311) + 0.2f * noise2(s / 1.7f, 7.5f, 1312);
  g.depth = std::clamp(firm, 0.45f, 1.2f) * (b.snowy ? 0.062f : 0.022f + 0.045f * g.mud);
  const float ground = t.heightAt(rp.pos.x, rp.pos.z) + kTrailFlush;
  g.bed = a > 0 ? eased(ground, g.floor - ground, a) : -1e9f;
  return g;
}

float rutFresh(const RutGround& g, float off, float s) {
  if (g.mud > 0) {
    // Churned: lumps a hand across, the biggest by the line's sides, and
    // the slumped remains of older ruts.
    const float lumps = 0.016f * noise2(off / 0.16f, s / 0.21f, 1321) + 0.008f * noise2(off / 0.06f, s / 0.075f, 1322);
    const float o1 = 0.11f + 0.09f * noise2(s / 3.3f, 1.5f, 1323), o2 = -0.13f + 0.09f * noise2(s / 2.9f, 2.5f, 1324);
    auto old = [&](float o) { return std::exp(-(off - o) * (off - o) / (0.045f * 0.045f)); };
    return g.depth + (0.6f + 0.6f * g.mud) * lumps - 0.018f * g.mud * std::max(old(o1), old(o2));
  }
  // Snow: softly uneven, with the drifted-in tracks of whoever rode before:
  // two of them, each wandering over the groomed width and fading in and out.
  float h = g.depth + 0.007f * noise2(off / 0.35f, s / 0.5f, 1331) + 0.003f * noise2(off / 0.09f, s / 0.11f, 1332);
  for (int i = 0; i < 2; i++) {
    const float o = (i ? 0.24f : -0.2f) + 0.2f * noise2(s / 7.0f, 4.5f + float(i), 1333) + 0.05f * noise2(s / 1.9f, 6.5f + float(i), 1334);
    const float there = sstep(-0.15f, 0.3f, noise2(s / 19.0f, 8.5f + float(i), 1335));
    const float q = (off - o) / 0.06f;
    // (A dent the drift has all but filled: at 2 cm deep a low sun drew it
    // as dark as the bike's own rut, ahead of the bike.)
    h -= there * 0.008f * std::exp(-q * q);
  }
  return h;
}

float rutPressed(const RutGround& g, float off, float s) {
  const float was = rutFresh(g, off, s), side = off < 0 ? -1.0f : 1.0f;
  // The channel: each wall leaning its own way out, crumbled in and out.
  const float crumble = noise2(s / 0.13f, side * 11.5f, 1341), slow = noise2(s / 0.9f, side * 13.5f, 1342);
  // (And here and there a hand's length of it has broken off and slid in.)
  const float slump = sstep(0.25f, 0.6f, noise2(s / 0.37f, side * 17.5f, 1344));
  const float foot = kTyre + 0.004f * slow + 0.006f * slump, rim = foot + kWall * (0.8f + 0.9f * std::max(0.0f, crumble) + 1.3f * slump) + 0.25f * g.depth;
  const float a = std::fabs(off);
  // What it pushed out, heaped along the rim: more on one side than the
  // other, in lumps, falling away to where the ground wasn't touched.
  const float wide = g.mud > 0 ? 0.07f : 0.06f;
  const float heap = g.depth * (g.mud > 0 ? 0.5f : 0.38f) * std::max(0.1f, 0.8f + 0.5f * slow + 0.8f * crumble) * (1 - 0.7f * slump);
  const float lump = 1 + 0.8f * noise2(off / 0.04f, s / 0.09f, 1343);
  const float edge = was + heap * lump * (1 - sstep(0.0f, wide * (1 + 0.4f * slow), a - rim));
  return edge * sstep(foot, rim, a);
}

uint32_t RutTrail::wheelCode(float s0, float front) {
  return 0x40000000u | uint32_t((std::clamp(front - s0, -100.0f, 100.0f) + 128) * 4096 + 0.5f);
}

float RutTrail::pressed(float along, uint32_t code) {
  const float d = std::max(0.0f, along - (float(code & 0xFFFFF) / 4096 - 128));
  return std::clamp(1 - d * d / kNose2, 0.0f, 1.0f);
}

const std::vector<float>& RutTrail::columns() {
  static const std::vector<float> c = [] {
    std::vector<float> r{0};
    for (float x = 0.015f; x < 0.158f; x += 0.0145f) r.push_back(x);
    for (float x : {0.18f, 0.21f, 0.245f, 0.28f, 0.32f, 0.36f, 0.4f, 0.45f, 0.51f, 0.58f, 0.67f, 0.78f, 0.92f, 1.1f, 1.35f, kEdge}) r.push_back(x);
    std::vector<float> all;
    for (size_t i = r.size(); i-- > 1;) all.push_back(-r[i]);
    all.insert(all.end(), r.begin(), r.end());
    return all;
  }();
  return c;
}

void RutTrail::addRow(const Stage& st, Chunk& c) const {
  const std::vector<float>& cols = columns();
  Row r;
  r.s = float(c.k) * kChunk + float(c.rows.size()) * kStep;
  const RutGround g = rutGround(st, r.s);
  r.soft = g.amount > 0;
  const RoadPoint rp = st.road.at(r.s);
  const Terrain& t = *st.terrain;
  const size_t n = cols.size();
  r.p.resize(n), r.q.resize(n), r.ao.assign(n, 0);
  // The land the edges ease into, every so often across (it is metres
  // across per triangle), just under it at the very edge.
  static constexpr float kAt[] = {-kEdge, -1.1f, -0.55f, 0, 0.55f, 1.1f, kEdge};
  float land[7];
  if (r.soft)
    for (int i = 0; i < 7; i++) land[i] = t.heightAt(rp.pos.x + rp.right.x * kAt[i], rp.pos.z + rp.right.z * kAt[i]) + kTrailFlush;
  const float half = flatHalf(g) + 0.08f * noise2(r.s / 1.7f, 21.5f, 1351), halfR = flatHalf(g) + 0.08f * noise2(r.s / 1.7f, 23.5f, 1351);
  // (A groomed trail's lips stand on it as on the ribbon under it.)
  const bool snowy = biome(st.course.biome).snowy;
  const float lip[2] = {snowy ? 0.5f * groomedLip(r.s + st.road.lead, false) : 0.0f, snowy ? 0.5f * groomedLip(r.s + st.road.lead, true) : 0.0f};
  for (size_t i = 0; i < n; i++) {
    const float off = cols[i];
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
    if (!r.soft) {
      p.y = g.floor - 0.12f;
      r.p[i] = r.q[i] = p;
      continue;
    }
    const float x = std::clamp((off + kEdge) / 0.55f, 0.0f, 5.999f);
    const int j = int(x);
    const float ground = land[j] + (land[j + 1] - land[j]) * (x - float(j));
    // (The trail leans with the hillside, and so does this: over the land
    // by as much as the line is, out to where it eases down into it.)
    const float over = g.floor - land[3];
    const float keep = g.amount * (1 - sstep(0.0f, kFade, std::fabs(off) - (off < 0 ? half : halfR)));
    const float out = std::fabs(off), L = lip[off > 0];
    const float bank = L * g.amount * sstep(0.5f, 0.78f, out) * (1 - sstep(0.8f, 1.2f, out));
    auto y = [&](float h) { return eased(ground, over + h, keep) + bank; };
    const float fresh = rutFresh(g, off, r.s), pressed = std::fabs(off) < 0.3f ? rutPressed(g, off, r.s) : fresh;
    r.p[i] = {p.x, y(fresh), p.z};
    r.q[i] = {p.x, y(pressed), p.z};
    // Shut in by the walls: the sky's light reaches the floor through the
    // gap over it.
    r.ao[i] = std::clamp((g.depth - pressed) / 0.05f, 0.0f, 1.0f) * g.amount;
  }
  c.rows.push_back(std::move(r));
}

namespace {
// Across: where the land's look is taken.
constexpr float kLookAt[] = {-kEdge, -0.6f, 0, 0.6f, kEdge};
}  // namespace

bool RutTrail::begin(const Stage& st, Chunk& c) const {
  bool soft = false;
  for (const Row& r : c.rows) soft |= r.soft;
  if (!soft) return false;
  const size_t nv = columns().size() * c.rows.size();
  c.lie.pos.resize(nv), c.press.pos.resize(nv), c.lie.nrm.resize(nv), c.press.nrm.resize(nv);
  c.lie.col.resize(nv), c.lie.mat.resize(nv), c.lie.uv.assign(nv, Vector2{0, 0});
  if (!biome(st.course.biome).snowy) c.lie.blend.assign(nv, 0);
  c.box = {{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}};
  // (landLookAt finds a triangle each time.)
  for (int i = 0; i < Chunk::kLooks; i++) {
    const RoadPoint rp = st.road.at(float(c.k) * kChunk + 0.5f * float(i));
    for (float x : kLookAt) c.look.push_back(st.terrain->landLookAt(rp.pos.x + rp.right.x * x, rp.pos.z + rp.right.z * x));
  }
  return true;
}

void RutTrail::shapeRow(const Stage& st, Chunk& c) const {
  const std::vector<float>& cols = columns();
  const int n = int(cols.size()), rows = int(c.rows.size()), r = c.shaped++;
  const Biome& b = biome(st.course.biome);
  auto normal = [&](auto at, int i) {
    const Vector3 across = Vector3Subtract(at(r, std::min(i + 1, n - 1)), at(r, std::max(i - 1, 0)));
    const Vector3 along = Vector3Subtract(at(std::min(r + 1, rows - 1), i), at(std::max(r - 1, 0), i));
    const Vector3 q = Vector3Normalize(Vector3CrossProduct(along, across));
    return q.y < 0 ? Vector3Negate(q) : q;
  };
  auto photo = [&](uint8_t m) { return m && !isPlantMaterial(m) ? m : mat(groundMaterial(b.id)); };
  const Row& row = c.rows[size_t(r)];
  const float lr = std::min(float(r) * kStep / 0.5f, float(Chunk::kLooks) - 1.001f);
  const int l0 = int(lr);
  const float mud = b.snowy ? 0.0f : st.terrain->mudAt(row.s);
  for (int i = 0; i < n; i++) {
    const size_t v = size_t(r) * size_t(n) + size_t(i);
    const float off = cols[size_t(i)];
    c.lie.pos[v] = row.p[size_t(i)], c.press.pos[v] = row.q[size_t(i)];
    c.lie.nrm[v] = normal([&](int R, int I) { return c.rows[size_t(R)].p[size_t(I)]; }, i);
    // (Its length says how shut in it is: world.hlsli morphed.)
    c.press.nrm[v] = Vector3Scale(normal([&](int R, int I) { return c.rows[size_t(R)].q[size_t(I)]; }, i), 1 - 0.5f * row.ao[size_t(i)]);
    int j = 0;
    while (j < 3 && off > kLookAt[j + 1]) j++;
    const float u = (off - kLookAt[j]) / (kLookAt[j + 1] - kLookAt[j]);
    const Terrain::LandLook* L = &c.look[size_t(l0 * Chunk::kAcross + j)];
    Color k = mixc(mixc(L[0].col, L[1].col, u), mixc(L[Chunk::kAcross].col, L[Chunk::kAcross + 1].col, u), lr - float(l0));
    if (b.snowy) {
      // As the groomed ribbon is painted: its packed snow's colour in the middle, the land's at the edge.
      k = mixc(k, b.trailDirt, 0.5f * (1 - sstep(0.45f, 1.2f, std::fabs(off))));
      c.lie.mat[v] = mat(Material::Snow);
    } else {
      // The land's look, worn and wetted per pixel as the ribbon's is
      // (world_ps trailBare and its mud, by these).
      const Terrain::LandLook& N = L[u < 0.5f ? 0 : 1];
      c.lie.mat[v] = photo(N.m0);
      c.lie.blend[v] = N.m1 && !isPlantMaterial(N.m1) && N.w1 > 0.004f ? uint16_t(N.m1 | (uint16_t(std::lround(N.w1 * 255)) << 8)) : uint16_t(0);
      // (Wet through in the bottom, the churned sides drying, as the ribbon's
      // rut: soaked all the way across it was one pale sheet of sky.)
      const float a = std::fabs(off), dry = 0.45f + 0.15f * noise2(off / 0.2f, row.s / 0.35f, 1361);
      const float wet = (dry + (1 - dry) * (1 - sstep(0.04f, 0.1f, a))) * (1 - sstep(0.35f, 0.95f, a));
      c.lie.uv[v] = {kTrailU + off, 1.0f + std::clamp(mud * wet, 0.0f, 1.0f)};
    }
    // How far along the length, for the shader: the byte its alpha is.
    k.a = (unsigned char)(r * 3);
    c.lie.col[v] = k;
    c.box.min = Vector3Min(c.box.min, Vector3Min(c.lie.pos[v], c.press.pos[v]));
    c.box.max = Vector3Max(c.box.max, Vector3Max(c.lie.pos[v], c.press.pos[v]));
  }
}

void RutTrail::send(Chunk& c) const {
  const int n = int(columns().size()), rows = int(c.rows.size());
  std::vector<uint32_t> ix;
  ix.reserve(size_t(rows - 1) * size_t(n - 1) * 6);
  for (int r = 0; r + 1 < rows; r++) {
    if (!c.rows[size_t(r)].soft && !c.rows[size_t(r) + 1].soft) continue;
    for (int i = 0; i + 1 < n; i++) {
      const uint32_t p = uint32_t(r * n + i), q = p + uint32_t(n);
      ix.insert(ix.end(), {p, q, q + 1, p, q + 1, p + 1});
    }
  }
  // (The second pose brings only where it is and which way it faces.)
  c.triangles = int(ix.size() / 3);
  if (c.triangles) c.set = Soup::uploadMorph({&c.lie, &c.press}, &ix);
}

void RutTrail::follow(const Stage& st, float front, bool all) {
  if (!gRuts || st.course.bike != Bike::Mtb) {
    if (!chunks_.empty()) clear();
    front_ = front;
    return;
  }
  // A jump: what lies behind it is fresh again.
  if (front < front_ - 0.5f || front > front_ + 3.0f) {
    if (front_ > -1e8f || from_ < -1e8f) from_ = front;
  }
  front_ = front;
  const int first = int(std::floor((front - kReach) / kChunk)), last = int(std::floor((front + kReach) / kChunk));
  for (size_t i = 0; i < chunks_.size();) {
    if (chunks_[i].k < first || chunks_[i].k > last) {
      if (chunks_[i].set.gpu) UnloadMesh(chunks_[i].set);
      chunks_[i] = std::move(chunks_.back());
      chunks_.pop_back();
    } else {
      i++;
    }
  }
  // The nearest to the wheel first (ahead before behind), a few rows a
  // frame (a row laid is 2, shaped 1): at 15 m/s five rows go by in one.
  int budget = all ? 1 << 30 : 24;
  const int here = int(std::floor(front / kChunk));
  auto work = [&](int k) {
    if (k < first || k > last || budget <= 0) return;
    Chunk* c = nullptr;
    for (Chunk& q : chunks_)
      if (q.k == k) c = &q;
    if (!c) {
      chunks_.push_back(Chunk{});
      c = &chunks_.back();
      c->k = k;
    }
    if (c->done) return;
    while (int(c->rows.size()) < kRows && budget > 0) addRow(st, *c), budget -= 2;
    if (int(c->rows.size()) < kRows || budget <= 0) return;
    if (c->look.empty() && !begin(st, *c)) {
      c->done = true, c->rows = {};
      return;
    }
    while (c->shaped < kRows && budget > 0) shapeRow(st, *c), budget--;
    if (c->shaped < kRows || budget <= 0) return;
    send(*c);
    c->done = true;
    c->rows = {}, c->look = {}, c->lie = {}, c->press = {};
    budget -= 10;
  };
  for (int d = 0; d <= last - first && budget > 0; d++) {
    work(here + d);
    if (d) work(here - d);
  }
}

void RutTrail::clear() {
  for (Chunk& c : chunks_)
    if (c.set.gpu) UnloadMesh(c.set);
  chunks_.clear();
  from_ = front_ = -1e9f;
}

void RutTrail::draw(SceneSink& out, Vector3 eye, const Matrix& viewProj) const {
  if (chunks_.empty() || !gRuts) return;
  const Matrix id = MatrixIdentity();
  out.setLodFade(0, kReach * 0.85f, 0.25f);  // (dissolves into the ribbon under it)
  for (const Chunk& c : chunks_) {
    if (!c.set.gpu) continue;
    const Vector3 m = Vector3Scale(Vector3Add(c.box.min, c.box.max), 0.5f);
    const float dx = m.x - eye.x, dz = m.z - eye.z;
    if (dx * dx + dz * dz > (kReach + 3) * (kReach + 3) || !boxInView(c.box, viewProj)) continue;
    const float s0 = float(c.k) * kChunk;
    // (A length the ridden stretch starts in stays fresh behind the start:
    // to the length, which is behind the camera by then.)
    PoseMix mix = PoseMix::between(0, 1, 0);
    mix.wheel = wheelCode(s0, s0 + kChunk <= from_ ? -1e6f : front_);
    out.drawMorph(c.set, mix, id);
  }
  out.setLodFade(0, 0, 0);
}

long RutTrail::triangles() const {
  long n = 0;
  for (const Chunk& c : chunks_) n += c.triangles;
  return n;
}

int RutTrail::chunks() const {
  int n = 0;
  for (const Chunk& c : chunks_) n += c.triangles > 0;
  return n;
}

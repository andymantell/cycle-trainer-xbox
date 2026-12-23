#include "wake.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "material.h"
#include "meshes.h"
#include "noise.h"
#include "obstacle.h"
#include "rut.h"
#include "stage.h"

namespace {

Color mixc(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto m = [&](unsigned char x, unsigned char y) { return (unsigned char)std::lround(float(x) + (float(y) - float(x)) * t); };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), 255};
}

// How readily each biome's trail takes a print: soft loam in the woods and
// on the hills, deep in sand and snow, little on dry hard pack and rock.
float softness(BiomeId b) {
  switch (b) {
    case BiomeId::Rainforest: return 0.75f;  // (wet red clay)
    case BiomeId::Dunes: return 0.85f;
    case BiomeId::Winter: return 0.9f;
    case BiomeId::Canyon:
    case BiomeId::Provence: return 0.25f;
    case BiomeId::Savanna:
    case BiomeId::Tuscany: return 0.32f;
    case BiomeId::Volcano: return 0.45f;  // (Rotorua's pumice loam)
    default: return 0.5f;
  }
}

}  // namespace

TrackGround trackGround(const Stage& st, float s) {
  TrackGround g;
  const Course& c = st.course;
  if (c.bike != Bike::Mtb || !st.terrain) return g;
  const Terrain& t = *st.terrain;
  if (t.form.bridgeAt(s, 0.5f)) return g;  // (the deck's planks)
  for (const Obstacle& o : c.obstacles)
    if (!o.missed && s > o.at - 1.0f && s < o.at + o.length + 1.0f) return g;  // (rocks, roots, logs: their own surfaces)
  const RoadPoint rp = st.road.at(s);
  if (t.onChannel(rp.pos.x, rp.pos.z)) return g;  // a ford: through the water
  const Biome& b = biome(c.biome);
  const float mud = t.mudAt(s);
  // Patchy: firmer ground here and there takes less of it (but mud all of it).
  const float firm = 0.65f + 0.35f * noise2(s / 7.0f, 3.5f, 611) + 0.15f * noise2(s / 2.1f, 5.5f, 612);
  g.depth = std::clamp(softness(b.id) * std::clamp(firm, 0.3f, 1.0f) + (1.0f - softness(b.id)) * mud, 0.0f, 1.0f);
  // The colour of the trail there (as trailSurface paints its worn line),
  // the bottom of the print darker: packed, shaded, wetter.
  Color ground = t.groundAt(rp.pos.x, rp.pos.z);
  Color line = mixc(ground, b.trailDirt, 0.3f);
  line = mixc(line, Color{0x3a, 0x2e, 0x24, 255}, 0.75f * mud);  // (trailSurface's wet mud)
  if (b.snowy) line = mixc(ground, Color{0x9c, 0xa8, 0xbc, 255}, 0.35f);  // packed snow, blue-grey in its groove
  g.tint = line;
  return g;
}

// --- the wake -----------------------------------------------------------------

void RiderWake::follow(Vector3 front, Vector3 rear, float clock) {
  if (haveBike_ && Vector3Distance(rear, rear_) > 3.0f) n_ = 0;  // a jump: a new line
  front_ = front, rear_ = rear, haveBike_ = true;
  // A point each kSpacing ridden, from the rear wheel back.
  if (n_ == 0 || Vector3Distance(rear, hist_[0].p) >= kSpacing) {
    for (int i = std::min(n_, kHistory - 1); i > 0; i--) hist_[i] = hist_[i - 1];
    hist_[0] = {rear, clock};
    n_ = std::min(n_ + 1, kHistory);
  }
}

void RiderWake::prime(const Stage& st, float s, float speed, float clock, float wheelFront, float wheelRear) {
  n_ = 0;
  haveBike_ = false;
  auto on = [&](float d) {
    RoadPoint rp = st.road.at(d);
    return rp.pos;
  };
  speed = std::max(speed, 1.0f);
  for (int i = kHistory - 1; i >= 0; i--) {
    const float back = float(i) * kSpacing;
    follow(on(s + wheelFront - back), on(s + wheelRear - back), clock - back / speed);
  }
  follow(on(s + wheelFront), on(s + wheelRear), clock);
}

void RiderWake::put(FrameView& f, float clock) const {
  for (auto& w : f.wake) w = {0, 0, 0, 0};
  if (!haveBike_) return;
  f.wake[0] = {front_.x, front_.y, front_.z, 1};
  f.wake[1] = {rear_.x, rear_.y, rear_.z, 1};
  for (int i = 0; i < n_; i++) {
    // Pressed flat as the wheels and the legs go by, standing up again over
    // the next second or two; and the line fades out at its far end, so it
    // never stops short.
    const float age = std::max(0.0f, clock - hist_[i].t);
    float w = age < 0.25f ? 1.0f : std::exp(-(age - 0.25f) / kRecover);
    w *= std::clamp(float(kHistory - i) / 4.0f, 0.0f, 1.0f);
    const Vector3 p = hist_[i].p;
    f.wake[2 + i] = {p.x, p.y, p.z, w < 0.02f ? 0.0f : w};
  }
}

// --- tyre tracks --------------------------------------------------------------

float TyreTracks::trailTopAt(const Stage& st, float s) {
  // As trailSurface: each road point's worn line on the land, kTrailFlush
  // over it, with the trail's lumps; straight between the points.
  const Road& road = st.road;
  const Terrain& t = *st.terrain;
  const float k = std::clamp(s + road.lead, 0.0f, float(road.pts.size() - 1));
  const size_t k0 = std::min(size_t(k), road.pts.size() - 2);
  const float f = k - float(k0);
  if (road.wayAt(s, true)) return road.at(s).pos.y - 0.02f;  // (round by the easier line)
  auto top = [&](size_t i) {
    const Vector3 p = road.pts[i].pos;
    const float y = t.heightAt(p.x, p.z) + kTrailFlush + trailRough(st.course, float(i) - road.lead, &t.form) + t.earth().lift(float(i) - road.lead);
    // (Over a culvert the trail goes on across the cut the water runs in.)
    return t.onChannel(p.x, p.z) ? std::max(y, p.y - 0.02f) : y;
  };
  return top(k0) + (top(k0 + 1) - top(k0)) * f;
}

void TyreTracks::freeChunk(Chunk& c) {
  UnloadMesh(c.groove), UnloadMesh(c.tread), UnloadMesh(c.plain);
  c.groove = c.tread = c.plain = Mesh{};
}

void TyreTracks::build(const Stage& st, Chunk& c) const {
  if (!c.groove.gpu) {
    ReserveMesh(&c.groove, kGrooveRoom);
    ReserveMesh(&c.plain, kGrooveRoom);
    ReserveMesh(&c.tread, kTreadRoom);
  }
  // Only the stretch since the last call: [grooveTo, s1) and [treadTo, s1).
  Soup groove, tread;
  const Biome& b = biome(st.course.biome);
  const uint8_t m = mat(b.snowy ? Material::Snow : b.dunes ? Material::Sand : Material::Dirt);
  // A 2.4" tyre's print: about 6 cm across, wider in mud.
  const float kLift = 0.012f, kTreadLift = 0.0035f;
  struct Sample {
    Vector3 p, r;
    TrackGround g;
  };
  auto sample = [&](float s) {
    const RoadPoint rp = st.road.at(s);
    Sample o{rp.pos, rp.right, trackGround(st, s)};
    o.p.y = trailTopAt(st, s) + kLift;
    // (Where the wheel presses a true rut, on its floor.)
    if (gRuts) o.p.y = std::max(o.p.y, rutGround(st, s).bed + 0.002f);
    return o;
  };
  auto half = [](const TrackGround& g) { return 0.026f + 0.012f * g.depth; };
  Vector3& mid = c.midSum;
  int& mids = c.mids;
  BoundingBox& box = c.box;
  // The groove: a strip a sample long at a time, darker by how deep (from
  // where the last call left it). Whole samples only (counted from the
  // chunk's start) until the chunk is done: the last few centimetres wait
  // under the wheel for the next call, so every chunk has the same strips
  // however the frames fall (and fits kGrooveRoom).
  const float grooveEnd = c.sealed ? c.s1 : c.s0 + std::floor((c.s1 - c.s0) / kStep + 1e-3f) * kStep;
  Sample a = sample(c.grooveTo);
  for (float s = c.grooveTo; s < grooveEnd - 1e-4f;) {
    const float s2 = std::min(s + kStep, grooveEnd);
    const Sample z = sample(s2);
    mid = Vector3Add(mid, a.p), mids++;
    box.min = Vector3Min(box.min, a.p), box.max = Vector3Max(box.max, a.p);
    if (a.g.depth > 0.05f && z.g.depth > 0.05f) {
      const float ha = half(a.g), hz = half(z.g);
      const Vector3 al = Vector3Add(a.p, Vector3Scale(a.r, -ha)), ar = Vector3Add(a.p, Vector3Scale(a.r, ha));
      const Vector3 zl = Vector3Add(z.p, Vector3Scale(z.r, -hz)), zr = Vector3Add(z.p, Vector3Scale(z.r, hz));
      const Color ka = shade(a.g.tint, 1 - 0.16f * a.g.depth), kz = shade(z.g.tint, 1 - 0.16f * z.g.depth);
      const Color k[3] = {ka, kz, kz}, k2[3] = {ka, kz, ka};
      const uint8_t mm[3] = {m, m, m};
      groove.tri(al, zl, zr, k, mm);
      groove.tri(al, zr, ar, k2, mm);
      // (In mud, as wet as the trail's rut under it: world_ps's mud sheen.)
      const float wa = st.terrain->mudAt(s), wz = st.terrain->mudAt(s2);
      if (wa > 0 || wz > 0 || !groove.uv.empty()) {
        groove.uv.resize(groove.pos.size(), Vector2{0, 0});
        const Vector2 ua{0, wa > 0 ? 1 + wa : 0}, uz{0, wz > 0 ? 1 + wz : 0};
        const size_t n = groove.pos.size();
        groove.uv[n - 6] = ua, groove.uv[n - 5] = uz, groove.uv[n - 4] = uz, groove.uv[n - 3] = ua, groove.uv[n - 2] = uz, groove.uv[n - 1] = ua;
      }
    }
    a = z, s = s2;
  }
  c.grooveTo = std::max(c.grooveTo, grooveEnd);
  // The tread up close: rows of knob prints (a pair in the middle, then
  // one wider; the shoulder knobs either side by turns), deepest of all.
  for (float s = std::ceil(c.treadTo / kPitch) * kPitch; s < c.s1; s += kPitch) {
    const Sample q = sample(s);
    if (q.g.depth <= 0.05f) continue;
    const int row = int(std::lround(s / kPitch));
    const Color dark = shade(q.g.tint, 1 - 0.42f * q.g.depth);
    const RoadPoint rp = st.road.at(s);
    const Vector3 fw = rp.forward;
    auto knob = [&](float across, float w, float len) {
      const Vector3 c0 = Vector3Add(Vector3Add(q.p, Vector3Scale(q.r, across)), Vector3{0, kTreadLift, 0});
      const Vector3 hx = Vector3Scale(q.r, w / 2), hz = Vector3Scale(fw, len / 2);
      const Vector3 p0 = Vector3Subtract(Vector3Subtract(c0, hx), hz), p1 = Vector3Add(Vector3Subtract(c0, hx), hz);
      const Vector3 p2 = Vector3Add(Vector3Add(c0, hx), hz), p3 = Vector3Subtract(Vector3Add(c0, hx), hz);
      tread.tri(p0, p1, p2, dark, m);
      tread.tri(p0, p2, p3, dark, m);
      if (const float w = st.terrain->mudAt(s); w > 0 || !tread.uv.empty()) {
        tread.uv.resize(tread.pos.size() - 6, Vector2{0, 0});
        tread.uv.insert(tread.uv.end(), 6, Vector2{0, w > 0 ? 1 + w : 0});
      }
    };
    const float hw = half(q.g);
    if (row % 2 == 0) knob(-0.009f, 0.011f, 0.011f), knob(0.009f, 0.011f, 0.011f);
    else knob(0.0f, 0.02f, 0.009f);
    knob((row % 2 ? 1.0f : -1.0f) * (hw - 0.007f), 0.009f, 0.013f);
  }
  c.treadTo = std::max(c.treadTo, c.s1);  // (rows before s1 are done)
  // Onto the GPU after what is there already. (Out of room can't happen
  // with kGrooveRoom/kTreadRoom; if it did the print would just stop.)
  overflows_ += !groove.appendTo(c.groove, 0);
  overflows_ += !tread.appendTo(c.tread, 0);
  // Further off the tread is finer than a pixel: the groove alone, a shade
  // darker for it.
  for (auto& k : groove.col) k = shade(k, 0.88f);
  overflows_ += !groove.appendTo(c.plain, 0);
  c.mid = mids ? Vector3Scale(mid, 1.0f / float(mids)) : Vector3{};
  c.drawBox = {Vector3Subtract(box.min, {0.1f, 0.1f, 0.1f}), Vector3Add(box.max, {0.1f, 0.1f, 0.1f})};
}

void TyreTracks::lay(const Stage& st, float upTo) {
  if (st.course.bike != Bike::Mtb) return;
  upTo = std::min(upTo, st.road.last() - 1);
  if (upTo <= laid_) return;
  Chunk* touched = nullptr;
  while (laid_ < upTo - 1e-4f) {
    if (chunks_.empty() || chunks_.back().sealed) {
      Chunk c;
      c.s0 = c.s1 = c.grooveTo = c.treadTo = laid_;
      chunks_.push_back(c);
    }
    Chunk& c = chunks_.back();
    const float end = c.s0 + kChunk;
    c.s1 = std::min(end, upTo);
    laid_ = c.s1;
    if (c.s1 >= end - 1e-4f) {
      c.sealed = true;
      build(st, c);
      touched = nullptr;
    } else {
      touched = &c;
    }
  }
  if (touched) build(st, *touched);
  // Forget what is far behind.
  while (!chunks_.empty() && chunks_.front().s1 < laid_ - kKeep) {
    freeChunk(chunks_.front());
    chunks_.pop_front();
  }
}

void TyreTracks::follow(const Stage& st, float front) {
  if (st.course.bike != Bike::Mtb) return;
  // A jump (a scrub, the tour's next stop, a new stage): a new track from here.
  if (front < laid_ - 0.5f || front > laid_ + 3.0f) {
    laid_ = front;
    if (!chunks_.empty()) chunks_.back().sealed = true;
    return;
  }
  // (A couple of samples at a time: only the new ones go up.)
  if (front - laid_ >= 2 * kStep) lay(st, front);
}

void TyreTracks::prime(const Stage& st, float s0, float s) {
  clear();
  laid_ = std::max(s0, st.road.first() + 1);
  lay(st, s);
}

void TyreTracks::clear() {
  for (Chunk& c : chunks_) freeChunk(c);
  chunks_.clear();
  laid_ = -1e9f;
}

void TyreTracks::draw(SceneSink& out, Vector3 eye, const Matrix& viewProj) const {
  const Matrix id = MatrixIdentity();
  for (const Chunk& c : chunks_) {
    const float dx = c.mid.x - eye.x, dz = c.mid.z - eye.z, d2 = dx * dx + dz * dz;
    if (d2 > 90.0f * 90.0f || !boxInView(c.drawBox, viewProj)) continue;
    if (d2 < kDetail * kDetail) {
      if (c.groove.vertexCount) out.draw(c.groove, id);
      if (c.tread.vertexCount) out.draw(c.tread, id);
    } else if (c.plain.vertexCount) {
      out.draw(c.plain, id);
    }
  }
}

long TyreTracks::triangles() const {
  long n = 0;
  for (const Chunk& c : chunks_) n += c.groove.triangleCount + c.tread.triangleCount;
  return n;
}

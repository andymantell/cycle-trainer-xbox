#include "road.h"
#include "trail_character.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "landform.h"
#include "noise.h"
#include "place.h"

RoadPoint Road::at(float s) const {
  float i0 = std::clamp(s + lead, 0.0f, float(pts.size() - 1));
  size_t i = std::min(size_t(i0), pts.size() - 2);
  float f = i0 - float(i);
  const RoadPoint &a = pts[i], &b = pts[i + 1];
  RoadPoint r;
  r.pos = Vector3Lerp(a.pos, b.pos, f);
  r.forward = Vector3Normalize(Vector3Lerp(a.forward, b.forward, f));
  r.right = Vector3Normalize(Vector3Lerp(a.right, b.right, f));
  r.hairpin = a.hairpin + (b.hairpin - a.hairpin) * f;
  r.outside = f < 0.5f ? a.outside : b.outside;
  r.played = a.played || b.played;
  if (const Way* w = ways.empty() ? nullptr : wayAt(s, true)) {
    // Round by the easier line: its own offset and height (easing on and
    // off the trail's at its ends), and pointing along it.
    const float x = std::clamp((s - w->from) / Way::step, 0.0f, float(w->off.size()) - 1.001f);
    const size_t j = size_t(x);
    const float u = x - float(j), z = w->off[j] + (w->off[j + 1] - w->off[j]) * u;
    const float along = std::min(s - w->from, w->to - s);
    r.pos = Vector3Add(r.pos, Vector3Scale(r.right, z));
    r.pos.y += (w->y[j] + (w->y[j + 1] - w->y[j]) * u - r.pos.y) * smoothstep(0.0f, 2.0f, along);
    auto turnAt = [&](size_t q) { return (w->off[std::min(q + 1, w->off.size() - 1)] - w->off[q > 0 ? q - 1 : 0]) / (2 * Way::step); };
    const float turn = turnAt(j) + (turnAt(j + 1) - turnAt(j)) * u;
    r.forward = Vector3Normalize(Vector3Add(r.forward, Vector3Scale(r.right, turn)));
    r.right = Vector3Normalize(Vector3CrossProduct(r.forward, {0, 1, 0}));
    return r;
  }
  if (!over.empty()) {
    auto o = std::upper_bound(over.begin(), over.end(), s, [](float v, const Over& e) { return v < e.from; });
    if (o != over.begin()) {
      --o;
      const float x = (s - o->from) / o->step;
      if (x < float(o->y.size() - 1)) {
        const size_t j = size_t(x);
        r.pos.y += o->y[j] + (o->y[j + 1] - o->y[j]) * (x - float(j));
      }
    }
  }
  return r;
}

const Road::Way* Road::wayAt(float s, bool takenOnly) const {
  for (const Way& w : ways)
    if (s > w.from && s < w.to && (w.taken || !takenOnly)) return &w;
  return nullptr;
}

static int64_t pathCell(float x, float z) { return (int64_t(std::floor(x / 8)) << 32) ^ int64_t(uint32_t(int(std::floor(z / 8)))); }

void Road::addPath(std::vector<Vector3> p) {
  const int id = int(paths.size());
  for (int i = 0; i + 1 < int(p.size()); i++) {
    // (Every square within reach of the stretch.)
    const float x0 = std::min(p[size_t(i)].x, p[size_t(i) + 1].x) - 4, x1 = std::max(p[size_t(i)].x, p[size_t(i) + 1].x) + 4;
    const float z0 = std::min(p[size_t(i)].z, p[size_t(i) + 1].z) - 4, z1 = std::max(p[size_t(i)].z, p[size_t(i) + 1].z) + 4;
    for (float x = std::floor(x0 / 8) * 8; x <= x1; x += 8)
      for (float z = std::floor(z0 / 8) * 8; z <= z1; z += 8) pathsNear[pathCell(x + 1, z + 1)].push_back({id, i});
  }
  paths.push_back(std::move(p));
}

float Road::wayDist(float x, float z) const {
  float best = 1e9f;
  if (!paths.empty())
    if (auto at = pathsNear.find(pathCell(x, z)); at != pathsNear.end())
      for (auto [id, i] : at->second) {
        const Vector3 &a = paths[size_t(id)][size_t(i)], &b = paths[size_t(id)][size_t(i) + 1];
        const float ex = b.x - a.x, ez = b.z - a.z;
        const float v = std::clamp(((x - a.x) * ex + (z - a.z) * ez) / std::max(1e-6f, ex * ex + ez * ez), 0.0f, 1.0f);
        best = std::min(best, std::hypot(x - a.x - ex * v, z - a.z - ez * v));
      }
  for (const Way& w : ways) {
    const size_t mid = size_t(std::clamp((w.from + w.to) / 2 + lead, 0.0f, float(pts.size() - 1)));
    if (std::hypot(pts[mid].pos.x - x, pts[mid].pos.z - z) > (w.to - w.from) / 2 + 12) continue;
    Vector3 a{};
    for (size_t k = 0; k < w.off.size(); k++) {
      // (Off the trail's own points, whether it is being taken or not.)
      const float f = std::clamp(std::min(w.from + float(k) * Way::step, w.to) + lead, 0.0f, float(pts.size()) - 1.001f);
      const RoadPoint &p = pts[size_t(f)], &q = pts[size_t(f) + 1];
      const float u = f - std::floor(f);
      const Vector3 right = Vector3Lerp(p.right, q.right, u);
      const Vector3 b = Vector3Add(Vector3Lerp(p.pos, q.pos, u), Vector3Scale(right, w.off[k]));
      if (k > 0) {
        const float ex = b.x - a.x, ez = b.z - a.z;
        const float v = std::clamp(((x - a.x) * ex + (z - a.z) * ez) / std::max(1e-6f, ex * ex + ez * ez), 0.0f, 1.0f);
        best = std::min(best, std::hypot(x - a.x - ex * v, z - a.z - ez * v));
      }
      a = b;
    }
  }
  return best;
}

float Road::distTo(float x, float z, float sHint, float window) const {
  if (pts.size() < 2) return 1e9f;
  const int n = int(pts.size());
  const int c = int(std::lround(sHint + lead));
  const int i0 = std::clamp(c - int(window), 0, n - 2), i1 = std::clamp(c + int(window), 0, n - 2);
  float best = 1e18f;
  for (int i = i0; i <= i1; i++) {
    const Vector3 &a = pts[size_t(i)].pos, &b = pts[size_t(i) + 1].pos;
    const float dx = b.x - a.x, dz = b.z - a.z, L = dx * dx + dz * dz;
    const float u = L > 0 ? std::clamp(((x - a.x) * dx + (z - a.z) * dz) / L, 0.0f, 1.0f) : 0.0f;
    const float ex = a.x + u * dx - x, ez = a.z + u * dz - z;
    best = std::min(best, ex * ex + ez * ez);
  }
  return std::sqrt(best);
}

namespace {
const float kPi = 3.14159265f;

float wrap(float a) {
  while (a > kPi) a -= 2 * kPi;
  while (a < -kPi) a += 2 * kPi;
  return a;
}

// How a real line runs over open ground, measured from OpenStreetMap
// (2026-12): it isn't a wave. It's straights joined by bends, each bend
// its own kind. Over Glentress, Coed y Brenin and Cannock Chase's
// singletrack about half the length is straight (runs of ~20 m, a tenth
// over 50 m), and per kilometre there are ~15 kinks (8-25 degrees round
// ~30 m), ~9 bends (25-60 degrees round ~13 m) and 2-10 tight turns
// (60-120 degrees round ~6 m). Alpine roads (Alpe d'Huez, Stelvio) and
// Somerset lanes are 40-67% straight, with ~5 kinks, 1-4 bends round
// 25-35 m and about one tight corner round 15-20 m per kilometre.
//
// The bends are joined to the straights by spirals: the curvature builds
// over a few metres (a trail) or a few dozen (a road), as a rider's line
// or a highway engineer's transition curve does, so the rider leans in
// smoothly instead of rocking.
class Alignment {
 public:
  Alignment(bool trail, uint32_t seed, TrailCharacter kind) : trail_(trail), kind_(kind), rng_(seed) {}

  bool busy() const { return left_ > 0 || turning_ || std::fabs(k_ - target_) > 1e-5f; }

  // Choose the next element. dev: the heading's angle off the stage's
  // axis (+ to the right); grade: the mean slope ahead (rise/run);
  // settle: 0 just after a stack of switchbacks, 1 well clear of one.
  // gentle: sweeping bends only; straight > 0: the next that many metres
  // must be straight (they're close, so run straight from here).
  // ahead: metres to the next stretch that must be straight.
  // twisty: 0..1, how much this stretch of trail winds through itself (one
  // tight bend straight into the next, hardly a straight between).
  void next(float dev, float grade, float settle, bool gentle = false, float straight = 0, float ahead = 1e9f, float twisty = 0) {
    if (gentle) twisty = 0;
    const float limit = (trail_ ? 1.2f + 0.2f * twisty : 0.95f) * (0.25f + 0.75f * settle);
    const bool wasTurn = lastTurn_;
    if (straight > 0) {
      left_ = straight, target_ = 0, lastTurn_ = false;
      return;
    }
    // After a straight, a bend; after a bend, usually a straight, sometimes
    // straight into another one (an S, or more of the same way round).
    bool turn = !wasTurn || u() < (trail_ ? std::max(0.3f + 0.55f * twisty, !gentle && kind_ == TrailCharacter::Flow ? 0.62f : 0.0f) : 0.2f);
    // Well off the axis, turn back towards it rather than run on away.
    if (!turn && std::fabs(dev) > limit) turn = true;
    if (!turn) {
      // Straights: longer on the flat and on a gentle road, shorter where
      // a trail drops steeply (it snakes down).
      float median = trail_ ? 17.0f : 50.0f;
      if (std::fabs(grade) < 0.02f) median *= 1.4f;
      if (trail_ && grade < -0.04f) median *= 0.75f;
      median *= 1 - 0.55f * twisty;
      if (!gentle && kind_ == TrailCharacter::Flow) median *= 0.6f;
      float len = std::clamp(median * std::exp((trail_ ? 0.6f : 0.85f) * gauss()), trail_ ? 5.0f : 15.0f, trail_ ? 70.0f : 400.0f);
      // A straight that would run on into one that must be (a bridge's)
      // makes one long one: bend first instead, and line up after.
      if (ahead < len + 40 && ahead > 40) turn = true;
      else {
        left_ = len;
        target_ = 0;
        lastTurn_ = false;
        return;
      }
    }
    // Which kind of bend. Climbing gently, a trail takes more tight turns
    // (it works up the slope in traverses); a steep road more bends.
    float tight = trail_ ? (grade > 0.02f ? 0.3f : 0.17f) : (std::fabs(grade) > 0.04f ? 0.16f : 0.08f);
    tight += 0.38f * twisty;
    // (A flow trail's bends are wide and run one into the next; an old
    // technical trail finds the tight way round everything.)
    const bool flow = !gentle && kind_ == TrailCharacter::Flow, tech = !gentle && kind_ == TrailCharacter::Tech;
    if (flow) tight *= 0.4f;
    if (tech) tight += 0.12f;
    const float mids = !trail_ ? 0.42f : flow ? 0.62f : 0.38f;
    if (gentle) tight = 0;
    float r = u(), angle, radius;
    if (r < tight) {
      angle = trail_ ? lerp(1.05f, 1.9f, u()) : lerp(1.05f, 1.6f, u());
      radius = trail_ ? (flow ? lerp(8.0f, 12.0f, u()) : lerp(5.0f, tech ? 7.5f : 9.0f, u())) : lerp(18.0f, 32.0f, u());
    } else if (r < tight + mids) {
      angle = flow ? lerp(0.65f, 1.3f, u()) : lerp(0.44f, 1.05f, u());
      radius = trail_ ? lerp(9.0f, 20.0f, u()) : lerp(30.0f, 75.0f, u());
    } else {
      angle = trail_ ? lerp(0.15f, 0.44f, u()) : lerp(0.1f, 0.35f, u());
      radius = trail_ ? lerp(12.0f, 35.0f, u()) : lerp(60.0f, 180.0f, u());
    }
    // Which way: more often back towards the axis the further off it, and
    // an S after a bend (the other way round from the one before).
    float back = 0.5f + 0.45f * std::clamp(dev / limit, -1.0f, 1.0f);  // chance of turning left (-)
    int dir = u() < back ? -1 : 1;
    // (A flow trail's nearly always: two wide bends the same way bring it back beside itself.)
    if (wasTurn && u() < std::max(0.75f + 0.2f * twisty, flow ? 0.95f : 0.0f)) dir = -lastDir_;
    // Never further off the axis than the limit: shorten the bend, or turn the other way.
    if (std::fabs(dev + dir * angle) > limit) {
      float room = limit - dir * dev;
      if (room > 0.15f) angle = std::min(angle, room);
      else dir = -dir, angle = std::min(angle, limit + std::fabs(dev));
    }
    if (gentle) radius *= trail_ ? 3.0f : 1.6f, angle = std::min(angle, 0.7f);
    target_ = dir / radius;
    want_ = angle;
    turned_ = 0;
    turning_ = true;
    lastTurn_ = true;
    lastDir_ = dir;
    left_ = 0;
  }

  // One metre on: the curvature (radians per metre, + to the right).
  float step() {
    float rate = trail_ ? 0.025f : 0.003f;  // how fast the curvature builds, per metre
    if (turning_) {
      // Let the curvature go in time to run out of the bend at its angle
      // (the spiral out turns k^2 / 2 rate more).
      float out = k_ * k_ / (2 * rate);
      if (turned_ + out >= want_) target_ = 0, turning_ = false;
    }
    k_ += std::clamp(target_ - k_, -rate, rate);
    turned_ += std::fabs(k_);
    if (!turning_ && std::fabs(k_) < 1e-5f && left_ > 0) left_ -= 1;
    return k_;
  }

  // Someone else steered this metre (a stack of switchbacks): pick up from
  // that curvature, and start afresh once back on open ground.
  void follow(float turn) {
    k_ = turn;
    target_ = 0, turning_ = false, left_ = 0, lastTurn_ = true;
  }

 private:
  // (By hand, not std::uniform_real_distribution / normal_distribution:
  // those differ between standard libraries, and every build must lay the
  // same line, so the Windows game rides what the Linux tests checked.)
  float u() { return float(rng_() & 0xFFFFFF) / float(0x1000000); }
  float gauss() {
    float a = std::max(u(), 1e-7f), b = u();
    return std::sqrt(-2 * std::log(a)) * std::cos(6.2831853f * b);
  }
  static float lerp(float a, float b, float t) { return a + (b - a) * t; }
  bool trail_;
  TrailCharacter kind_;
  std::mt19937 rng_;
  float k_ = 0, target_ = 0, want_ = 0, turned_ = 0, left_ = 0;
  bool turning_ = false, lastTurn_ = false;
  int lastDir_ = 1;
};
}  // namespace

namespace {
// Where the line must keep calm, per metre of the road (index = course
// distance + lead): 0 anywhere, 1 gentle (sweeping bends only: through a
// gorge, a village, along a river or a ridge), 2 straight (a bridge and its
// approaches, a trail's built features).
enum Calm : unsigned char { Free = 0, Gentle = 1, Straight = 2 };

// played: metres to fold into hairpins though the climb doesn't ask for them (foldForPlay).
// wind: with a trail's twisty stretches (false: the plain draft its places are planned on).
Road layRoad(const Course& c, float lead, float tail, const std::vector<unsigned char>& zones, const std::vector<char>& played, bool wind) {
  std::mt19937 rng(c.seed * 7919u + 17u);
  std::uniform_real_distribution<float> u(0, 1);
  const int n = int(lead + c.length + tail) + 1;
  auto courseAt = [&](int i) { return float(i) - lead; };
  auto heightAt = [&](float s) {
    if (s < 0) return s * c.gradeAt(0) / 100.0f;
    if (s > c.length) return c.heightAt(c.length) + (s - c.length) * c.gradeAt(c.length) / 100.0f;
    return c.heightAt(s);
  };
  auto meanGrade = [&](float s, float span) {
    float a = std::clamp(s, 0.0f, c.length), b = std::clamp(s + span, 0.0f, c.length);
    return b - a < 1 ? 0.0f : (c.heightAt(b) - c.heightAt(a)) / (b - a);
  };

  // A mountain bike trail twists more and folds into tight switchbacks on
  // shorter, gentler climbs than a road would.
  const bool trail = c.bike == Bike::Mtb;
  const TrailCharacter kind = trailCharacter(c);
  const bool stacks = wind && kind == TrailCharacter::Switchback;  // (folds wherever it climbs)
  const float foldGrade = trail ? 0.04f : 0.055f, foldSpan = trail ? 300.0f : 600.0f;
  const int minFold = trail ? 300 : 700;

  // Where to fold into hairpins: a long run that averages over 5.5%.
  std::vector<char> lacets(size_t(n), 0);
  for (int i = 0; i < n; i++) {
    float s = courseAt(i);
    // (A trail folds going down as well as up.)
    const float ahead = meanGrade(s, foldSpan), dir = trail && ahead < 0 ? -1.0f : 1.0f;
    // (A switchback climb, on gentler ground too, but not through a gorge or by a river.)
    bool gentler = stacks && dir > 0;
    for (int k = 0; k < int(foldSpan) + 60 && gentler; k += 10) gentler = zones[size_t(std::clamp(i + k - 30, 0, n - 1))] != Gentle;
    const float from = gentler ? 0.03f : foldGrade;
    if (dir * ahead > (dir < 0 ? 0.055f : from) && dir * meanGrade(s - foldSpan / 3, foldSpan * 0.67f) > from - 0.01f)
      for (int k = 0; k < int(foldSpan) && i + k < n; k++) lacets[size_t(i + k)] = 1;
  }
  // Short folds look silly: drop runs of hairpins shorter than 700 m.
  for (int i = 0; i < n;) {
    int j = i;
    while (j < n && lacets[size_t(j)] == lacets[size_t(i)]) j++;
    if (lacets[size_t(i)] && j - i < minFold) std::fill(lacets.begin() + i, lacets.begin() + j, 0);
    i = j;
  }

  // (And where a trail's builder folded it for the fun of it: foldForPlay.)
  for (int i = 0; i < n; i++)
    if (played[size_t(i)]) lacets[size_t(i)] = 1;
  // How much each part of a trail winds: its character changes every couple
  // of hundred metres, from open and flowing to tight and twisty.
  auto twistyAt = [&](float s) {
    if (!trail || !wind) return 0.0f;
    const float t = smoothstep(-0.25f, 0.2f, noise2(s / 170.0f, 7.5f, c.seed * 131u + 61u));
    return kind == TrailCharacter::Tech ? 0.35f + 0.6f * t : kind == TrailCharacter::Flow ? 0.35f * t : t;
  };

  Road road;
  road.width = c.roadWidth;
  road.lead = lead;
  road.tail = tail;
  road.pts.resize(size_t(n));

  // The turtle. Heading is an angle in the X-Z plane; increasing it turns
  // the road to the rider's right.
  float x = 0, z = 0;
  const float axis0 = kPi / 2;  // +Z: away from the overview camera
  float heading = axis0;
  enum { Meander, Leg, Hairpin, Exit } state = Meander;
  int side = u(rng) < 0.5f ? 1 : -1;  // which way the current leg runs
  float stackAxis = 0, calm = 1e9f, held = 0, lastRaw = axis0;
  bool folding = false;  // in a hairpin folded for play (to its end, past the last metre asked for)
  float legLeft = 0, legAngle = 0, radius = 15, turned = 0, wiggleAmp = 0, wigglePh = 0;
  const uint32_t ns = c.seed * 31u + 5u;
  // The whole stage bends round in a broad arc, left or right, so its
  // block stays compact instead of running off in a line.
  // (A trail's is gentler: its tighter wandering would close the arc into a loop.)
  const float bend = (u(rng) < 0.5f ? -1.0f : 1.0f) * (2.4f + 1.4f * u(rng)) * (trail ? 0.8f : 1.0f);
  Alignment lay(trail, c.seed * 2654435761u + 99u, wind ? kind : TrailCharacter::Mixed);
  for (int i = 0; i < n; i++) {
    float s = courseAt(i);
    float rawAxis = axis0 + bend * std::clamp(s / c.length, -0.05f, 1.05f) + 0.3f * noise2(s / 1600.0f, 0.5f, ns);
    // A trail's axis holds still through a stack of switchbacks and picks
    // up from there after it, so the trail leaves the stack the way the
    // stack was going rather than turning back across its legs.
    if (trail && (state == Leg || state == Hairpin)) held += rawAxis - lastRaw;
    lastRaw = rawAxis;
    float axis = rawAxis - held;
    float turn = 0, pin = 0;
    auto steer = [&](float target, float maxRate) {
      turn = std::clamp(wrap(target - heading) * 0.06f, -maxRate, maxRate);
    };
    switch (state) {
      case Meander: {
        // Open ground: laid the way a real line is, element by element (see
        // the Alignment above): a straight, then a bend of some kind, then
        // another straight or straight into the next bend.
        calm += 1;
        float settle = smoothstep(0.0f, trail ? 140.0f : 350.0f, calm);
        if (!lay.busy()) {
          // How calm the line must be here and over the next stretch.
          const int look = trail ? 30 : 90;
          int mode = Free, straightIn = 1 << 20, straightFor = 0;
          for (int k = 0; k < 160 && i + k < n; k++) {
            unsigned char m = zones[size_t(i + k)];
            if (k < look && m == Gentle) mode = std::max(mode, int(Gentle));
            if (m == Straight && straightIn > k) straightIn = k;
          }
          if (straightIn < look) {
            int j = i + straightIn;
            while (j < n && zones[size_t(j)] == Straight) j++;
            straightFor = j - i;
          }
          lay.next(wrap(heading - axis), meanGrade(s, 150), settle, mode == Gentle, straightIn < look ? float(straightFor) : 0.0f,
                   float(straightIn), twistyAt(s));
        }
        turn = lay.step();
        if (lacets[size_t(i)]) {
          state = Leg;
          stackAxis = axis;
          legAngle = (u(rng) - 0.5f) * (trail ? 0.06f : 0.18f);
          legLeft = trail ? (played[size_t(i)] ? 12 + u(rng) * 12 : 45 + u(rng) * 40) : 60 + u(rng) * 120;  // the first leg starts from the middle
        }
        break;
      }
      case Leg: {
        float wig = wiggleAmp * std::sin(legLeft / 45.0f + wigglePh);
        // A trail's stack holds its line (its legs are short, so the
        // stage's slow bend would fan them out until they cross).
        steer((trail ? stackAxis : axis) + side * (kPi / 2 + legAngle) + wig, trail ? 1.0f / 9 : 1.0f / 22.0f);
        if (trail) turn = std::clamp(wrap(stackAxis + side * (kPi / 2 + legAngle) + wig - heading) * 0.2f, -1.0f / 9, 1.0f / 9);
        legLeft -= 1;
        if (!lacets[size_t(i)]) {
          state = Exit;
        } else if (legLeft <= 0) {
          state = Hairpin;
          radius = trail ? (played[size_t(i)] ? 4.5f + u(rng) * 2.5f : 6.5f + u(rng) * 3.5f) : 9 + u(rng) * 12;
          turned = 0;
        }
        break;
      }
      case Hairpin: {
        // Half a circle back towards the axis, which carries the road up it.
        turn = (side > 0 ? -1.0f : 1.0f) / radius;
        turned += std::fabs(turn);
        pin = std::sin(std::min(1.0f, turned / kPi) * kPi);
        // A trail's bend ends when it faces straight back along the stack,
        // however it came in, so its legs stay parallel.
        bool done = trail ? turned > kPi / 2 && std::fabs(wrap(stackAxis - side * kPi / 2 - (heading + turn))) < std::fabs(turn)
                          : turned >= kPi;
        if (trail && turned > kPi * 1.4f) done = true;
        if (done) {
          side = -side;
          state = lacets[size_t(i)] ? Leg : Exit;
          float g = std::max(0.04f, std::fabs(meanGrade(s, 300)));
          // Legs as long as the slope between them allows (a face of ~1:1.6).
          legLeft = trail ? std::clamp(1.4f * radius / g * (0.4f + 0.6f * u(rng)), 32.0f, 90.0f)
                          : std::clamp(1.25f * radius / g * (0.55f + 0.45f * u(rng)), 80.0f, 330.0f);
          if (trail && played[size_t(i)]) legLeft = 24 + 20 * u(rng);
          legAngle = (u(rng) - 0.5f) * (trail ? 0.06f : 0.16f);
          // Trail legs run straight: they're close enough that a wiggle could meet the next.
          wiggleAmp = u(rng) < 0.4f ? (0.12f + 0.12f * u(rng)) * (trail ? 0.0f : 1.0f) : 0.0f;
          wigglePh = u(rng) * 6.28f;
        }
        break;
      }
      case Exit: {
        steer(axis, 1.0f / 25.0f);
        calm = 0;
        if (std::fabs(wrap(axis - heading)) < 0.15f) state = Meander;
        break;
      }
    }
    if (state != Meander) lay.follow(turn);
    heading = wrap(heading + turn);
    RoadPoint& p = road.pts[size_t(i)];
    p.pos = {x, heightAt(s), z};
    p.hairpin = pin;
    folding = pin > 0 && (folding || played[size_t(i)]);
    p.played = folding;
    p.outside = turn > 0.01f ? -1 : (turn < -0.01f ? 1 : 0);
    x += std::cos(heading);
    z += std::sin(heading);
  }

  for (size_t i = 0; i < road.pts.size(); i++) {
    size_t a = i == 0 ? 0 : i - 1, b = std::min(i + 1, road.pts.size() - 1);
    Vector3 d = Vector3Subtract(road.pts[b].pos, road.pts[a].pos);
    d.y = 0;
    road.pts[i].forward = Vector3Normalize(d);
    road.pts[i].right = Vector3Normalize(Vector3CrossProduct(road.pts[i].forward, {0, 1, 0}));
  }
  // Widen the hairpin weight so the barriers start a little before the bend.
  std::vector<float> pin(road.pts.size());
  std::vector<int> outside(road.pts.size());
  std::vector<char> fun(road.pts.size());
  for (size_t i = 0; i < pin.size(); i++) {
    float m = 0;
    int o = 0;
    bool play = false;
    for (int k = -8; k <= 8; k++) {
      size_t j = size_t(std::clamp<long>(long(i) + k, 0, long(pin.size()) - 1));
      if (road.pts[j].hairpin > m) m = road.pts[j].hairpin, o = road.pts[j].outside, play = road.pts[j].played;
    }
    fun[i] = play;
    pin[i] = m;
    outside[i] = o;
  }
  for (size_t i = 0; i < pin.size(); i++) road.pts[i].hairpin = pin[i], road.pts[i].outside = outside[i], road.pts[i].played = fun[i];
  return road;
}

// A trail also doubles back on itself where the land doesn't make it: a
// builder with a hillside to play with folds two or three hairpins into it
// every half kilometre or so. Only over open ground and through woods, clear
// of the streams' bridges, the rivers, the villages and the other places
// (which are planned first, and stay where they are: planLandform doesn't
// count these as switchbacks when it lays out its stretches), of the
// climbs' own switchbacks and of the summit. Which metres to fold.
std::vector<char> foldForPlay(const Course& c, const Road& road, const Landform& f, const std::vector<unsigned char>& calm) {
  const int n = int(road.pts.size());
  std::vector<char> out(size_t(n), 0);
  if (c.bike != Bike::Mtb || c.biome == BiomeId::CoastPath || c.plan.on) return out;
  const float summit = c.isClimb() ? c.summitAt() : -1e9f;
  int k = 0;
  for (float s = 150 + 160 * hash01(int(c.seed), 0, 9101u); s < c.length - 250; k++) {
    const float len = 100 + 70 * hash01(int(c.seed), k, 9103u);
    bool open = std::fabs(s + len / 2 - summit) > 200;
    for (float a = s - 60; a <= s + len + 90 && open; a += 2) {
      const int i = std::clamp(int(a + road.lead), 0, n - 1);
      const Stretch* st = f.at(a);
      open = road.pts[size_t(i)].hairpin < 0.02f && (a < s - 10 || a > s + len + 40 || calm[size_t(i)] == Free) &&
             !(st && st->kind != Setting::Woods) && !f.bridgeAt(a, 110);
      for (const River& r : f.rivers) open = open && (a < r.from - 125 || a > r.to + 125);
      // (Nor so near a gorge's wall or a hillside's drop that the folds lie across it.)
      for (const Stretch& w : f.stretches)
        if (w.kind != Setting::Woods && a > w.from - 90 && a < w.to + 90) open = false;
    }
    if (!open) {
      s += 20;
      continue;
    }
    for (int i = int(s + road.lead); i < int(s + len + road.lead); i++) out[size_t(i)] = 1;
    s += len + 260 + 260 * hash01(int(c.seed), k, 9107u);
  }
  return out;
}
// Where a trail comes back on itself at another height, too near for the
// land to be at both: the two places, by metre (or none).
// flow: a flow trail's wide bends drift alongside each other, where the land
// between them can't be level for both from a little further off.
bool foulsItself(const Road& road, bool flow, int* at, int* with) {
  const int n = int(road.pts.size());
  // (Not where a hairpin joins the two: its legs are meant to stand one over the other.)
  std::vector<int> pins(size_t(n) + 1, 0);
  for (int i = 0; i < n; i++) pins[size_t(i) + 1] = pins[size_t(i)] + (road.pts[size_t(i)].hairpin > 0.02f);
  for (int i = 0; i < n; i += 3)
    for (int j = i + 40; j < n;) {
      const Vector3 &p = road.pts[size_t(i)].pos, &q = road.pts[size_t(j)].pos;
      const float d = std::hypot(p.x - q.x, p.z - q.z);
      if ((d < 10 && std::fabs(p.y - q.y) > 1.7f) || (flow && d < 13 && std::fabs(p.y - q.y) > 1.3f && pins[size_t(j)] == pins[size_t(i)])) return *at = i, *with = j, true;
      j += std::max(1, int(d - 13));  // (it can't be nearer before that)
    }
  return false;
}
}  // namespace

// Laid twice: a first line shows where the stage's places fall (its
// gorges and villages, the streams' bridges, the rivers alongside: all
// chosen along the road from the course and the seed), then the line is
// laid again keeping calm through them, as a real road or trail does:
// straight over a bridge, sweeping gently through a gorge or a village
// and beside a river, and straight over a trail's built features.
// A real place's stage: the trail as it is on the map, from the stage's
// start (the stage's origin, at the land's height there) a metre at a
// time; its run-in and run-out are the trail before and after it, or
// straight on past the trail's ends.
static Road realRoad(const Course& c, float lead, float tail) {
  const RealPlace& pl = *c.place;
  Road road;
  road.width = c.roadWidth;
  road.lead = lead, road.tail = tail;
  const int n = int(lead + c.length + tail) + 1;
  road.pts.resize(size_t(n));
  const Vector2 o = pl.trailAt(c.placeFrom);
  const float y0 = pl.trailHeight(c.placeFrom);
  for (int i = 0; i < n; i++) {
    float s = float(i) - lead;
    Vector2 p = pl.trailAt(c.placeFrom + s);
    float y = s >= 0 && s <= c.length ? c.heightAt(s) : pl.trailHeight(c.placeFrom + s) - y0;
    road.pts[size_t(i)].pos = {p.x - o.x, y, p.y - o.y};
    road.pts[size_t(i)].hairpin = 0;
    road.pts[size_t(i)].outside = 0;
  }
  for (size_t i = 0; i < road.pts.size(); i++) {
    size_t a = i < 2 ? 0 : i - 2, b = std::min(i + 2, road.pts.size() - 1);
    Vector3 d = Vector3Subtract(road.pts[b].pos, road.pts[a].pos);
    d.y = 0;
    road.pts[i].forward = Vector3Normalize(d);
    road.pts[i].right = Vector3Normalize(Vector3CrossProduct(road.pts[i].forward, {0, 1, 0}));
  }
  return road;
}

Road buildRoad(const Course& c, float lead, float tail) {
  if (c.real()) return realRoad(c, lead, tail);
  const int n = int(lead + c.length + tail) + 1;
  std::vector<unsigned char> calm(size_t(n), Free);
  auto mark = [&](float from, float to, unsigned char m) {
    for (int i = std::max(0, int(std::floor(from + lead))); i <= std::min(n - 1, int(std::ceil(to + lead))); i++)
      calm[size_t(i)] = std::max(calm[size_t(i)], m);
  };
  const bool trail = c.bike == Bike::Mtb;
  auto given = [&] {
    for (const Landmark& lm : c.plan.landmarks) mark(lm.at - 60, lm.at + 60, Gentle);
    for (const Obstacle& o : c.obstacles) mark(float(o.at) - 6, float(o.at) + o.length + 6, Straight);
    // A coast path keeps to the cliff top, following the edge round in long
    // curves; it doesn't zigzag along it.
    if (c.biome == BiomeId::CoastPath) mark(-lead, c.length + tail, Gentle);
  };
  given();
  std::vector<char> played(size_t(n), 0);
  bool folded = false;
  Road road = layRoad(c, lead, tail, calm, played, folded);
  // (Calming the line can move where a stream finds a straight to cross:
  // again, until each bridge sits in calm it was laid for. The calm only
  // grows, so this settles; a few rounds is plenty.)
  bool more = false;
  auto need = [&](float from, float to, unsigned char m) {
    for (int i = std::max(0, int(std::floor(from + lead))); i <= std::min(n - 1, int(std::ceil(to + lead))); i++)
      more |= calm[size_t(i)] < m;
    mark(from, to, m);
  };
  // The calm a plan's places want.
  auto places = [&](const Landform& f) {
    // (A trail winds along a ridge or a hillside as it does anywhere, once
    // the draft has settled where they are.)
    for (const Stretch& st : f.stretches)
      if (st.kind == Setting::Gorge || st.kind == Setting::Village || ((!trail || !folded) && (st.kind == Setting::Ridge || st.kind == Setting::Balcony)))
        need(st.from - 40, st.to + 40, Gentle);
    for (const River& r : f.rivers) need(r.from - 120, r.to + 120, Gentle);
    // Straight over the deck and onto the banks; gently as far as
    // straightenBridges eases the line onto it, and a little more. (A road
    // comes at a bridge down a straight; a trail only lines up for it.)
    for (const Bridge& b : f.bridges) {
      // (Along the coast path's long gentle curves, easing onto a short
      // straight would itself be the sharpest bend: the whole ease is straight.)
      const float run = trail && c.biome != BiomeId::CoastPath ? 14.0f : kBridgeBank + kBridgeEase + 8;
      need(b.from - run, b.to + run, Straight);
      need(b.from - kBridgeBank - kBridgeEase - 10, b.to + kBridgeBank + kBridgeEase + 10, Gentle);
    }
  };
  Road plain;  // the draft the folds and the winding are added to
  int fixes = 0;
  for (int round = 0; round < 12; round++) {
    Landform f = planLandform(c, road);
    more = false;
    places(f);
    // (No fold where a gorge or a village has since moved to.)
    if (folded)
      for (const Stretch& st : f.stretches)
        if (st.kind != Setting::Woods)
          for (int i = std::max(0, int(st.from - 45 + lead)); i < std::min(n, int(st.to + 45 + lead)); i++)
            if (played[size_t(i)]) played[size_t(i)] = 0, more = true;
    if (!more || (!folded && round >= 3) || round >= 8) {
      // Settled: now a trail's twisty stretches and extra hairpins, in
      // what's left of the open ground, and round again in case that moved
      // a stream's crossing. (Drafted plain first: on a line that winds all
      // over, no river found a stretch to run beside and few streams a
      // place to cross.)
      if (folded) {
        // (Folds that came down on another part of the trail: without those
        // near there, then without any; then as drafted.)
        int a = 0, b = 0;
        if (!trail || !foulsItself(road, trailCharacter(c) == TrailCharacter::Flow, &a, &b)) break;
        if (++fixes > 3 || round == 11) return plain;
        for (int i = 0; i < n; i++)
          if (fixes == 3 || std::abs(i - a) < 160 || std::abs(i - b) < 160) played[size_t(i)] = 0;
        for (int i : {a, b}) mark(float(i) - lead - 50, float(i) - lead + 50, Gentle);
        road = layRoad(c, lead, tail, calm, played, folded);
        continue;
      }
      folded = true;
      plain = road;
      // (From the places as they are now: what the rounds so far kept calm
      // for a stream that has since moved is a long dull straight.)
      if (trail) {
        std::fill(calm.begin(), calm.end(), Free);
        given(), places(f);
      }
      played = foldForPlay(c, road, f, calm);
    }
    road = layRoad(c, lead, tail, calm, played, folded);
  }
  return road;
}

#include "herds.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <mutex>

#include "fauna.h"
#include "load_log.h"
#include "meshes.h"
#include "scene.h"
#include "stage.h"
#include "stage_view.h"

namespace {

constexpr float kPi = 3.14159265f;

// How each kind goes about it. Distances in metres, speeds in m/s, at full
// size. The strides are the models' own (build_mammals.py prints them): how
// far a stride of each carries the feet that are on the ground. The gazelle
// and the mule deer bound stiff-legged ("stotting"), all four feet off the
// ground most of the time: theirs is as far as they fly.
struct Kind {
  const char* name;
  float span;                  // body length
  float walkStride, runStride;
  float walk, run;             // (run 0: only walks off, at 1.6 times the walk)
  float watch, go;             // how near the rider comes before they look up, and before they leave
  float lo, hi;                // how far they go
  float runWithin;             // they run if the rider's nearer than this, else walk off
  float slope;                 // the steepest ground (its normal's y)
  float leap;                  // the wall it clears, running (metres; 0 none)
};
// Flight distances: red deer and zebra shy off at some tens of metres, deer
// further in the open; reindeer are herded and hardly bother; giraffes and
// elephants stand and stare, then walk away.
const Kind kKinds[] = {
    {"reddeer", 2.0f, 1.20f, 3.42f, 1.2f, 7.5f, 75, 42, 50, 85, 99, 0.72f, 1.3f},
    {"redstag", 2.1f, 1.34f, 4.12f, 1.2f, 7.5f, 75, 42, 50, 85, 99, 0.72f, 1.3f},
    {"sika", 1.4f, 0.84f, 2.65f, 1.0f, 6.0f, 65, 38, 40, 70, 99, 0.72f, 1.2f},
    {"roedeer", 1.15f, 0.70f, 2.21f, 0.9f, 6.5f, 70, 40, 50, 90, 99, 0.72f, 1.2f},
    {"muledeer", 1.7f, 0.98f, 2.60f, 1.1f, 5.6f, 80, 44, 50, 90, 99, 0.7f, 1.3f},
    {"reindeer", 1.9f, 1.15f, 1.44f, 1.1f, 3.4f, 45, 20, 25, 45, 14, 0.75f, 0},
    {"chamois", 1.25f, 0.75f, 2.57f, 0.9f, 6.5f, 80, 44, 45, 80, 99, 0.6f, 1.2f},
    {"impala", 1.4f, 0.85f, 3.02f, 1.0f, 8.0f, 80, 46, 50, 85, 99, 0.8f, 1.3f},
    {"gazelle", 1.0f, 0.63f, 2.40f, 0.8f, 5.6f, 85, 62, 45, 80, 99, 0.8f, 0},
    {"zebra", 2.3f, 1.53f, 3.97f, 1.4f, 8.0f, 90, 58, 45, 80, 38, 0.82f, 0},
    {"giraffe", 3.6f, 2.76f, 5.85f, 1.5f, 7.0f, 120, 60, 40, 65, 26, 0.86f, 0},
    {"elephant", 5.0f, 2.26f, 0, 1.15f, 0, 100, 58, 35, 60, 0, 0.86f, 0},
};
constexpr int kKindCount = int(sizeof kKinds / sizeof kKinds[0]);
int kindIndex(const std::string& n) {
  for (int i = 0; i < kKindCount; i++)
    if (n == kKinds[i].name) return i;
  return -1;
}

constexpr float kLively = 350;  // past this from the camera they stay as they are
constexpr float kCell = 6;      // standing_'s squares
constexpr float kLeap = 2.8f;   // metres before a wall a leap over it starts, and after it that it lands

float wrap(float a) { return std::remainder(a, 2 * kPi); }
Vector3 facing(float yaw) { return {std::cos(yaw), 0, -std::sin(yaw)}; }
float yawTo(Vector3 d) { return std::atan2(-d.z, d.x); }
float apart(Vector3 a, Vector3 b) { return std::hypot(a.x - b.x, a.z - b.z); }
float ease(float t) { return t * t * (3 - 2 * t); }

struct Slot {
  std::once_flag once;
  PoseSet s;
};
std::array<Slot, kKindCount> gSets;

void build(PoseSet& s, const std::string& kind) {
  const std::string base = "mam_" + kind + "_";
  std::vector<Soup> soups;
  auto take = [&](const std::string& what) {
    if (!hasPart(base + what)) return false;
    soups.push_back(poseSoup(base + what));
    return true;
  };
  auto run = [&](const char* what, int& first, int& n) {
    first = int(soups.size());
    for (n = 0; take(what + std::to_string(n));) n++;
  };
  if (!take("graze")) return;
  s.grazes = 1;
  while (take("graze" + std::to_string(s.grazes))) s.grazes++;
  run("up", s.up, s.ups);
  if (!take("alert")) return;
  s.alert = int(soups.size()) - 1;
  run("w", s.walk, s.walks);
  run("r", s.run, s.runs);
  if (!s.walks || !s.ups) return;
  std::vector<const Soup*> all;
  for (const Soup& q : soups) all.push_back(&q);
  // The strides come in and go out by the frame nearest to standing still.
  auto nearest = [&](int first, int n) {
    int best = first;
    float least = FLT_MAX;
    const std::vector<Vector3>& still = soups[size_t(s.alert)].pos;
    for (int i = first; i < first + n; i++) {
      float d = 0;
      for (size_t k = 0; k < still.size() && k < soups[size_t(i)].pos.size(); k++) {
        const Vector3 e = Vector3Subtract(still[k], soups[size_t(i)].pos[k]);
        d += e.x * e.x + e.y * e.y + e.z * e.z;
      }
      if (d < least) least = d, best = i;
    }
    return best;
  };
  s.walkIn = nearest(s.walk, s.walks);
  s.runIn = s.runs ? nearest(s.run, s.runs) : s.walkIn;
  s.reach = s.tall = 0;
  for (const Soup& q : soups)
    for (const Vector3& v : q.pos) s.reach = std::max(s.reach, std::hypot(v.x, v.z)), s.tall = std::max(s.tall, v.y);
  s.set = Soup::uploadMorph(all);  // (nothing, if they aren't all of one shape)
}

}  // namespace

const PoseSet& poseSet(const std::string& kind) {
  static const PoseSet none;
  const int i = kindIndex(kind);
  if (i < 0) return none;
  Slot& slot = gSets[size_t(i)];
  std::call_once(slot.once, [&] { build(slot.s, kind); });
  return slot.s;
}

// --- between poses -------------------------------------------------------------

void Posed::start(const PoseSet& s, bool up) {
  a = b = up ? s.alert : s.graze;
  t = 0, hold = 0;
}

float Posed::blend(const PoseSet& s) const {
  if (a == b) return 0;
  auto grazing = [&](int f) { return f < s.graze + s.grazes; };
  if (grazing(a) && grazing(b)) return ease(t);
  if (grazing(a) || a == s.alert) return t * t * (2 - t);        // (off gently, on into the next)
  if (grazing(b) || b == s.alert) return 1 - (1 - t) * (1 - t) * (1 + t);  // (and to rest)
  return t;
}

void Posed::step(const PoseSet& s, Gait gait, float dt, float metres, float walkStride, float runStride, bool hurry, std::mt19937& rng) {
  auto grazing = [&](int f) { return f < s.graze + s.grazes; };
  auto rising = [&](int f) { return f >= s.up && f < s.up + s.ups; };
  auto walking = [&](int f) { return f >= s.walk && f < s.walk + s.walks; };
  auto running = [&](int f) { return s.runs && f >= s.run && f < s.run + s.runs; };
  if (gait == Gait::Run && !s.runs) gait = Gait::Walk;
  for (int guard = 0; guard < 24; guard++) {
    if (a == b) {
      // At a pose: on towards what it wants.
      t = 0;
      int n = a;
      if (gait == Gait::Graze) {
        if (grazing(a)) {
          // Cropping round where it stands: the head a little to one side, then the other.
          hold -= dt;
          if (hold > 0 || s.grazes < 2) return;
          hold = std::uniform_real_distribution<float>(0.3f, 2.5f)(rng);
          n = s.graze + (a - s.graze + 1 + int(rng() % unsigned(s.grazes - 1))) % s.grazes;
          b = n;
          return;
        }
        if (rising(a)) n = a > s.up ? a - 1 : s.graze;
        else if (a == s.alert) n = s.up + s.ups - 1;
        else if (walking(a)) n = s.up + (s.ups > 1 ? 1 : 0);
        else n = s.alert;
      } else if (gait == Gait::Look) {
        if (a == s.alert) return;
        if (grazing(a)) n = s.up;
        else if (rising(a)) n = a + 1 < s.up + s.ups ? a + 1 : s.alert;
        else n = s.alert;
      } else {
        const bool run = gait == Gait::Run;
        if (grazing(a)) n = s.up;
        else if (rising(a) && a == s.up) n = a + (s.ups > 1 ? 1 : 0) == a ? s.walkIn : a + 1;
        else if (run) n = running(a) ? s.run + (a - s.run + 1) % s.runs : s.runIn;
        else n = walking(a) ? s.walk + (a - s.walk + 1) % s.walks : s.walkIn;
      }
      b = n;
    }
    // How far this step takes it.
    const bool cycle = (walking(a) && walking(b)) || (running(a) && running(b));
    float rate;  // of t, this step
    if (cycle) {
      // (Asked to stop in mid-stride, it finishes the step it is on.)
      const float per = running(a) ? runStride / float(s.runs) : walkStride / float(s.walks);
      rate = std::max(metres, gait == Gait::Graze || gait == Gait::Look ? per * 5 * dt : 0.0f) / std::max(per, 1e-3f);
    } else {
      float secs = 0.24f;
      if (grazing(a) && grazing(b)) secs = gait == Gait::Graze ? 1.6f : 0.3f;
      else if (grazing(a) || grazing(b) || a == s.alert || b == s.alert) secs = 0.36f;
      if (walking(a) || walking(b)) secs = 0.4f;
      if (running(a) || running(b)) secs = 0.22f;
      rate = dt / (secs * (hurry ? 0.6f : 1.0f));
    }
    t += rate;
    if (t < 1) return;
    const float over = cycle ? (t - 1) / rate : 0;  // (the share of this step not used)
    a = b, t = 0;
    if (over <= 0) return;
    metres *= over, dt *= over;
  }
}

// --- the herds -------------------------------------------------------------------

void Herds::clear() {
  herds_.clear();
  started_.clear();
  standing_.clear();
}

bool Herds::knows(const std::string& kind) { return kindIndex(kind) >= 0 && poseSet(kind).ok(); }

void Herds::arrive(const Stage& st) {
  clear();
  rng_.seed(st.course.seed * 6133u + unsigned(st.index) * 17u + 3u);
  half_ = st.road.width / 2;
  for (const Vector3& q : st.scenery.standing) {
    const float r = std::fabs(q.y) + (q.y < 0 ? kLeap : 0.4f);  // (with an animal's girth, or its leap over it)
    const int x0 = int(std::floor((q.x - r) / kCell)), x1 = int(std::floor((q.x + r) / kCell));
    const int z0 = int(std::floor((q.z - r) / kCell)), z1 = int(std::floor((q.z + r) / kCell));
    for (int x = x0; x <= x1; x++)
      for (int z = z0; z <= z1; z++) standing_[{x, z}].push_back(q);
  }
  std::map<int, std::vector<Place>> by;
  for (const Scenery::Beast& b : st.scenery.beasts) by[b.herd].push_back({b.p, b.yaw, b.scale, b.up, b.kind});
  for (const auto& kv : by) add(kv.second.front().kind, kv.second, -1);
  for (Herd& h : herds_)
    for (Beast& b : h.beasts) place(st, b, 0, true);
}

void Herds::add(const std::string& kind, const std::vector<Place>& places, int tag) {
  Herd h;
  h.tag = tag;
  h.wary = r(0.85f, 1.15f);
  for (const Place& q : places) {
    Beast b;
    b.kind = kindIndex(q.kind.empty() ? kind : q.kind);
    if (b.kind < 0) continue;
    const PoseSet& s = poseSet(kKinds[b.kind].name);
    if (!s.ok()) continue;
    b.pose.start(s, q.up);
    b.pose.hold = r(0, 2);
    b.doing = q.up ? 1 : 0;
    b.next = r(1, 12);
    b.p = q.p, b.yaw = b.steer = q.yaw, b.scale = q.scale;
    h.home = Vector3Add(h.home, q.p);
    h.beasts.push_back(b);
  }
  if (h.beasts.empty()) return;
  h.home = Vector3Scale(h.home, 1.0f / float(h.beasts.size()));
  for (const Beast& b : h.beasts) h.roam = std::max(h.roam, apart(b.p, h.home) + 4);
  herds_.push_back(std::move(h));
}

void Herds::drop(int tag) {
  herds_.erase(std::remove_if(herds_.begin(), herds_.end(), [&](const Herd& h) { return h.tag == tag; }), herds_.end());
}

bool Herds::has(const std::string& kind) const {
  for (const Herd& h : herds_)
    for (const Beast& b : h.beasts)
      if (kind == kKinds[b.kind].name) return true;
  return false;
}

// Where it can't be, whatever stands there: off the map, on the line, in the water.
bool Herds::wet(const Stage& st, Vector3 p) const {
  const Terrain& t = *st.terrain;
  return !t.inside(p.x, p.z, 8) || t.roadDistAt(p.x, p.z) < half_ + 4 || t.surfaceAt(p.x, p.z) < t.waterY + 0.3f ||
         t.riverAt(p.x, p.z) > 0.4f || t.channelAt(p.x, p.z) > 0.4f;
}

bool Herds::blocked(const Stage& st, float x, float z, float girth, float slope, const Vector3* from, bool leap) const {
  const Terrain& t = *st.terrain;
  if (wet(st, {x, 0, z})) return true;
  if (t.normalAt(x, z).y < slope) return true;
  auto it = standing_.find({int(std::floor(x / kCell)), int(std::floor(z / kCell))});
  if (it != standing_.end())
    for (const Vector3& q : it->second)
      if (const float d = std::hypot(q.x - x, q.z - z), reach = std::fabs(q.y); d < reach + girth) {
        if (leap && q.y < 0) continue;
        // (One already up against it may step away from it, not through it.)
        if (from) {
          const float was = std::hypot(q.x - from->x, q.z - from->z);
          if (was < reach + girth && d >= was) continue;
        }
        return true;
      }
  return false;
}

// Down on the ground under it, its back along the slope there.
void Herds::place(const Stage& st, Beast& b, float dt, bool snap) {
  const Terrain& t = *st.terrain;
  const Vector3 f = facing(b.yaw);
  const float half = 0.3f * kKinds[b.kind].span * b.scale;
  const float y0 = t.surfaceAt(b.p.x - f.x * half, b.p.z - f.z * half), y1 = t.surfaceAt(b.p.x + f.x * half, b.p.z + f.z * half);
  const float want = std::atan2(y1 - y0, 2 * half);
  b.pitch = snap ? want : b.pitch + (want - b.pitch) * std::min(1.0f, dt * 6);
  // Over a wall, running: up and over in one bound.
  const float was = b.lift;
  b.lift = 0;
  if (kKinds[b.kind].leap > 0 && b.speed > 2.5f) {
    auto it = standing_.find({int(std::floor(b.p.x / kCell)), int(std::floor(b.p.z / kCell))});
    if (it != standing_.end())
      for (const Vector3& q : it->second)
        if (q.y < 0) {
          const float u = std::hypot(q.x - b.p.x, q.z - b.p.z) / kLeap;
          if (u < 1) b.lift = std::max(b.lift, kKinds[b.kind].leap * (1 - u * u));
        }
  }
  if (b.speed > 0.5f && dt > 0 && (b.lift > 0 || was > 0)) b.pitch += (std::atan2(b.lift - was, b.speed * dt) - b.pitch) * std::min(1.0f, dt * 9);
  // (Between its fore and hind feet; where the ground humps between them, on it.)
  b.p.y = std::max((y0 + y1) / 2, std::min(t.surfaceAt(b.p.x, b.p.z), (y0 + y1) / 2 + 0.12f)) + b.lift;
}

// Off: all together, away from the line, more or less the way they were facing.
void Herds::go(const Stage& st, Herd& h, Vector3 rider) {
  Vector3 mid{};
  for (const Beast& b : h.beasts) mid = Vector3Add(mid, b.p);
  mid = Vector3Scale(mid, 1.0f / float(h.beasts.size()));
  const RoadPoint q = st.road.at(st.terrain->roadSAt(mid.x, mid.z));
  const Vector3 off = Vector3Subtract(mid, q.pos);
  const float side = off.x * q.right.x + off.z * q.right.z < 0 ? -1.0f : 1.0f;
  // (Not straight back up the way the rider is coming.)
  const Vector3 from = Vector3Subtract(mid, rider);
  const float ahead = from.x * q.forward.x + from.z * q.forward.z;
  const float along = ahead > 0 ? r(0.0f, 0.8f) : r(-0.8f, 0.2f);
  Vector3 w = Vector3Add(Vector3Scale(q.right, side), Vector3Scale(q.forward, along));
  w.y = 0;
  h.way = Vector3Normalize(w);
  h.mood = Mood::Go, h.t = 0;
  float dist = 0;
  {
    const Kind& k = kKinds[h.beasts.front().kind];
    dist = r(k.lo, k.hi);
  }
  float order = 0;
  for (Beast& b : h.beasts) {
    // The nearest to the rider start it, the rest a moment after.
    b.next = 0.15f + 0.035f * std::max(0.0f, apart(b.p, rider) - 15) * 0.5f + r(0, 0.5f) + order;
    order += 0.04f;
    b.left = dist * r(0.85f, 1.15f);
    b.steerIn = 0;
    if (b.doing != 3) b.doing = 1;
  }
  started_.push_back({kKinds[h.beasts.front().kind].name, mid});
}

bool Herds::stir(const Stage& st, const std::string& kind, Vector3 p) {
  Herd* best = nullptr;
  float least = FLT_MAX;
  for (Herd& h : herds_)
    for (const Beast& b : h.beasts)
      if (kind == kKinds[b.kind].name && apart(b.p, p) < least) least = apart(b.p, p), best = &h;
  if (!best) return false;
  if (best->mood == Mood::Go) return true;
  const RoadPoint q = st.road.at(st.terrain->roadSAt(best->home.x, best->home.z));
  go(st, *best, q.pos);
  for (int i = 0; i < 75; i++) stepHerd(st, *best, q.pos, 6, 1.0f / 30);
  return true;
}

void Herds::stepBeast(const Stage& st, Herd& h, Beast& b, Vector3 rider, float dt) {
  const Kind& k = kKinds[b.kind];
  const PoseSet& s = poseSet(k.name);
  const float d = apart(b.p, rider);
  b.next -= dt;
  Gait gait = Gait::Graze;
  float want = 0, turn = 0;  // the speed it's after, how fast it can turn
  bool hurry = false;
  float aim = b.yaw;
  // Going by itself to `to`: a step on to fresh grass, or round to face the rider.
  auto amble = [&](float speed) {
    gait = Gait::Walk, want = speed * std::sqrt(b.scale), turn = 1.1f;
    aim = yawTo(Vector3Subtract(b.to, b.p));
    b.left -= b.speed * dt;
  };
  // Broadside or facing away, some step round to look; the rest look back over a shoulder as they stand.
  auto face = [&] {
    const float to = yawTo(Vector3Subtract(rider, b.p));
    if (std::fabs(wrap(to - b.yaw)) < 1.1f) return;
    const float y = b.yaw + std::copysign(std::min(std::fabs(wrap(to - b.yaw)), 1.6f), wrap(to - b.yaw));
    b.to = Vector3Add(b.p, Vector3Scale(facing(y), 40));
    b.left = 0.9f * k.span * b.scale, b.doing = 2;
  };
  if (h.mood == Mood::Go && b.doing != 3 && b.next <= 0) b.doing = 3;
  switch (b.doing) {
    case 0:  // grazing
      if (h.mood == Mood::Calm && b.next <= 0) {
        const float q = r(0, 1);
        if (q < 0.4f) {
          b.doing = 1, b.next = r(2, 6);
        } else if (q < 0.9f) {
          // A step or two on, the way it was going, back toward the rest if it has strayed.
          float y = b.yaw + r(-0.7f, 0.7f);
          const float out = apart(b.p, h.home);
          if (out > h.roam * r(0.6f, 1.2f)) y = yawTo(Vector3Subtract(h.home, b.p)) + r(-0.5f, 0.5f);
          b.to = Vector3Add(b.p, Vector3Scale(facing(y), 40));
          b.left = k.span * b.scale * r(0.5f, 1.8f);
          b.doing = 2;
        } else {
          b.next = r(4, 12);
        }
      } else if (h.mood == Mood::Watch && b.next <= 0) {
        b.doing = 1, b.next = r(0.5f, 2.5f);
      }
      break;
    case 1:  // looking up
      gait = Gait::Look;
      if (h.mood == Mood::Calm && b.next <= 0) b.doing = 0, b.next = r(5, 16);
      if ((h.mood == Mood::Watch || h.mood == Mood::Back) && b.next <= 0) b.next = 1e9f, face();
      break;
    case 2: {  // a few steps
      amble(h.mood == Mood::Calm ? 0.55f * k.walk : 0.75f * k.walk);
      const Vector3 f = facing(b.yaw);
      const float L = 0.8f * k.span * b.scale;
      const bool shut = blocked(st, b.p.x + f.x * L, b.p.z + f.z * L, 0.25f * k.span * b.scale, k.slope);
      if (b.left <= 0 || (shut && !blocked(st, b.p.x, b.p.z, 0, 0))) {
        want = 0;
        if (shut) b.to = Vector3Add(b.p, Vector3Scale(f, -40));  // (round the other way, next time)
        b.doing = h.mood == Mood::Calm ? 0 : 1;
        b.next = h.mood == Mood::Calm ? r(5, 16) : 1e9f;
        gait = b.doing ? Gait::Look : Gait::Graze;
      }
      break;
    }
    case 3: {  // off
      const bool run = k.run > 0 && (d < k.runWithin || b.speed > 2.0f * k.walk);
      gait = run ? Gait::Run : Gait::Walk;
      hurry = true;
      const float ease = std::clamp(b.left / (run ? 12.0f : 3.0f), 0.25f, 1.0f);  // (slowing at the end of it)
      want = (run ? k.run : 1.6f * k.walk) * std::sqrt(b.scale) * ease;
      if (run && want < 2.2f * k.walk) gait = Gait::Walk, want = std::min(want, 1.6f * k.walk);
      turn = run ? 2.0f : 1.2f;
      b.left -= b.speed * dt;
      b.steerIn -= dt;
      if (b.steerIn <= 0) {
        b.steerIn = r(0.15f, 0.3f);
        // The herd's way, with the others, clear of what stands about.
        Vector3 w = h.way;
        Vector3 mid{};
        for (const Beast& o : h.beasts) {
          mid = Vector3Add(mid, o.p);
          if (&o == &b) continue;
          const float gap = apart(o.p, b.p), room = 1.1f * k.span;
          if (gap < room && gap > 1e-3f) w = Vector3Add(w, Vector3Scale({b.p.x - o.p.x, 0, b.p.z - o.p.z}, 1.2f * (room - gap) / (room * gap)));
        }
        mid = Vector3Scale(mid, 1.0f / float(h.beasts.size()));
        const float stray = apart(mid, b.p);
        if (stray > 8) w = Vector3Add(w, Vector3Scale({mid.x - b.p.x, 0, mid.z - b.p.z}, 0.35f / stray));
        const float y = yawTo(w), road = st.terrain->roadDistAt(b.p.x, b.p.z);
        const float girth = 0.12f * k.span * b.scale + 0.1f;  // (it slips between trees)
        const bool in = blocked(st, b.p.x, b.p.z, 0, 0);
        float least = FLT_MAX;
        bool open = false;  // some way on, for a few steps at least
        const bool leap = k.leap > 0 && run;
        for (int i = 0; i < 15; i++) {
          const float a = (i % 2 ? 1.0f : -1.0f) * float((i + 1) / 2) * 0.3f;
          const Vector3 f = facing(y + a);
          float cost = std::fabs(a) + 0.35f * std::fabs(wrap(y + a - b.yaw));
          const float far = 3 + 1.3f * b.speed;
          float clear = far * 1.5f;
          for (float L : {0.35f * far, 0.7f * far, far}) {
            const float x = b.p.x + f.x * L, z = b.p.z + f.z * L;
            if (blocked(st, x, z, in ? 0.1f : girth, k.slope, &b.p, leap)) cost += 6 * (1.3f - L / far), clear = std::min(clear, L * 0.7f);
            else if (L < 0.5f * far) open = true;
          }
          const float rd = st.terrain->roadDistAt(b.p.x + f.x * far, b.p.z + f.z * far);
          if (rd < road && rd < 70) cost += 2.0f * (road - rd) / far;  // (never back over the line)
          if (cost < least) least = cost, b.steer = y + a, b.clear = clear;
        }
        if (!open && b.left > 3) b.left = std::min(b.left, 3.0f);  // (hemmed in: it stops)
      }
      aim = b.steer;
      want = std::min(want, 1.5f + b.clear);  // (slowing for what's in the way)
      if (b.left <= 0) {
        // Far enough: a last few steps round, and a look back.
        b.doing = 1, b.next = r(0.2f, 1.2f), gait = Gait::Look, want = 0;
      }
      break;
    }
  }
  // Up to speed only once its legs are going; slowing takes a moment too.
  const float rate = gait == Gait::Run ? 5.0f : b.speed > 2.5f ? 5.0f : 1.8f;
  if (want > b.speed) {
    if (b.pose.striding(s)) b.speed = std::min(want, b.speed + rate * dt);
  } else {
    b.speed = std::max(want, b.speed - rate * 1.2f * dt);
  }
  float dy = wrap(aim - b.yaw);
  if (turn > 0 && b.speed > 0.1f) b.yaw = wrap(b.yaw + std::clamp(dy, -turn * dt, turn * dt));
  // Its legs keep to the gait its speed calls for: slowing from a run it walks the last of it.
  if (want == 0 && b.speed > 0.35f) gait = b.speed > 1.9f * k.walk && s.runs ? Gait::Run : Gait::Walk;
  float gone = b.speed * dt;
  if (gone > 0) {
    const Vector3 f = facing(b.yaw);
    float x = b.p.x + f.x * gone, z = b.p.z + f.z * gone;
    const bool leap = k.leap > 0 && b.speed > 2.5f;
    auto shut = [&] { return blocked(st, x, z, 0.1f, 0, &b.p, leap) && (!wet(st, b.p) || !wet(st, {x, 0, z})); };
    // (Not a step into the water, onto the line, or into a trunk: unless it's in one already.)
    bool stuck = shut();
    if (stuck && b.doing == 3) {
      // Running: it swerves round it.
      for (float a : {0.3f, -0.3f, 0.7f, -0.7f, 1.2f, -1.2f}) {
        const Vector3 g = facing(b.yaw + a);
        x = b.p.x + g.x * gone, z = b.p.z + g.z * gone;
        if (shut()) continue;
        b.yaw = wrap(b.yaw + std::clamp(a, -4 * dt, 4 * dt)), b.steer = b.yaw + a, b.steerIn = 0.15f;
        stuck = false;
        break;
      }
    }
    if (stuck) {
      b.speed = std::max(0.0f, b.speed - 14 * dt), gone = 0;
      b.steerIn = 0;
      if (b.doing == 3 && b.speed <= 0) b.left -= 6 * dt;  // (it gives up, if there's no way round)
    } else {
      b.p.x = x, b.p.z = z;
    }
    place(st, b, dt, false);
  }
  const float run = k.runStride * b.scale;
  // (A run's first strides are quick, short ones: not a slow-motion bound.)
  const float metres = gait == Gait::Run ? std::max(gone, run * 1.1f * dt) : gone;
  b.pose.step(s, gait, dt, metres, k.walkStride * b.scale, run, hurry, rng_);
}

void Herds::stepHerd(const Stage& st, Herd& h, Vector3 rider, float speed, float dt) {
  const Kind& k = kKinds[h.beasts.front().kind];
  float near = FLT_MAX;
  for (const Beast& b : h.beasts) near = std::min(near, apart(b.p, rider));
  const float watch = k.watch * h.wary, goAt = k.go * h.wary;
  h.t += dt;
  h.ignore = std::max(0.0f, h.ignore - dt);
  if (speed > 1) h.ignore = std::min(h.ignore, 2.0f);
  auto to = [&](Mood m) { h.mood = m, h.t = 0; };
  switch (h.mood) {
    case Mood::Calm:
      if (near < watch && h.ignore <= 0) {
        to(Mood::Watch);
        // One sees, and the others look up after it.
        for (Beast& b : h.beasts)
          if (b.doing != 2) b.next = std::min(b.next, 0.1f + 0.012f * std::max(0.0f, apart(b.p, rider) - near) + r(0, 1.6f));
      }
      break;
    case Mood::Watch:
      if ((near < goAt && speed > 0.5f && h.t > 0.6f) || near < 0.3f * goAt) go(st, h, rider);
      else if (near > watch * 1.15f || (h.t > 14 && speed < 0.5f)) {
        h.ignore = near > watch ? 0.0f : 45.0f;  // (someone standing still: they get used to it)
        to(Mood::Calm);
        for (Beast& b : h.beasts) b.next = r(0.5f, 7);
      }
      break;
    case Mood::Go: {
      bool all = true;
      for (const Beast& b : h.beasts) all = all && b.doing != 3 && b.next < 1e8f && h.t > 3 && b.speed < 0.3f;
      if (all || h.t > 40) {
        to(Mood::Back);
        for (Beast& b : h.beasts) b.left = 0, b.next = r(0.2f, 1.5f), b.doing = 1;
      }
      break;
    }
    case Mood::Back:
      // Looking back at the rider going by; on again if it follows, or grazing where they've come to.
      if (near < 0.75f * goAt && speed > 0.5f && h.t > 1) go(st, h, rider);
      else if (h.t > 5 && (near > goAt || h.t > 12)) {
        h.home = {};
        for (const Beast& b : h.beasts) h.home = Vector3Add(h.home, b.p);
        h.home = Vector3Scale(h.home, 1.0f / float(h.beasts.size()));
        h.ignore = 12;
        to(Mood::Calm);
        for (Beast& b : h.beasts) b.next = r(0.5f, 8);
      }
      break;
  }
  for (Beast& b : h.beasts) stepBeast(st, h, b, rider, dt);
  // Never one standing in another.
  for (size_t i = 0; i < h.beasts.size(); i++)
    for (size_t j = i + 1; j < h.beasts.size(); j++) {
      Beast &a = h.beasts[i], &b = h.beasts[j];
      if (a.speed < 0.05f && b.speed < 0.05f) continue;  // (standing: as they were put)
      const float room = 0.45f * (kKinds[a.kind].span * a.scale + kKinds[b.kind].span * b.scale) * 0.7f;
      const float gap = apart(a.p, b.p);
      if (gap >= room || gap < 1e-3f) continue;
      const float push = std::min(room - gap, 0.8f * dt);
      const Vector3 n{(a.p.x - b.p.x) / gap, 0, (a.p.z - b.p.z) / gap};
      for (Beast* q : {&a, &b}) {
        if (q->speed < 0.05f) continue;
        const float sg = q == &a ? push : -push;
        if (!blocked(st, q->p.x + n.x * sg, q->p.z + n.z * sg, 0.1f, 0, &q->p)) q->p.x += n.x * sg, q->p.z += n.z * sg;
      }
    }
}

void Herds::update(const Stage& st, Vector3 rider, float speed, Vector3 eye, float dt) {
  dt = std::min(dt, 0.15f);
  for (Herd& h : herds_) {
    float near = FLT_MAX;
    for (const Beast& b : h.beasts) near = std::min(near, apart(b.p, eye));
    if (near < kLively) stepHerd(st, h, rider, speed, dt);
  }
}

std::vector<Herds::Seen> Herds::seen() const {
  std::vector<Seen> out;
  for (size_t i = 0; i < herds_.size(); i++)
    for (const Beast& b : herds_[i].beasts) {
      const Vector3 f = facing(b.yaw);
      const PoseSet& s = poseSet(kKinds[b.kind].name);
      out.push_back({kKinds[b.kind].name, b.p, Vector3Scale(f, b.speed), f, kKinds[b.kind].span * b.scale, int(i), herds_[i].mood,
                     b.pose.a < s.graze + s.grazes && b.pose.b < s.graze + s.grazes});
    }
  return out;
}

void Herds::draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const {
  if (gHerdDraw == HerdDraw::Off || (shadow && gHerdDraw == HerdDraw::NoShadow)) return;
  for (const Herd& h : herds_)
    for (const Beast& b : h.beasts) {
      const Kind& k = kKinds[b.kind];
      const float d = Vector3Distance(b.p, eye);
      if (d > std::min(1100.0f, k.span * 420) || (shadow && d > 90)) continue;
      const PoseSet& s = poseSet(k.name);
      const float w = s.reach * b.scale, y = s.tall * b.scale;
      if (!shadow && !boxInView({{b.p.x - w, b.p.y - 0.5f, b.p.z - w}, {b.p.x + w, b.p.y + y + 0.5f, b.p.z + w}}, camViewProj)) continue;
      Vector3 f = Vector3Scale(facing(b.yaw), std::cos(b.pitch));
      f.y = std::sin(b.pitch);
      out.drawMorph(s.set, b.pose.a, b.pose.b, b.pose.blend(s), Fauna::orient(b.p, f, 0, b.scale));
    }
}

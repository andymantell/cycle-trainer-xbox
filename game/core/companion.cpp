#include "companion.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "course.h"
#include "fauna.h"
#include "meshes.h"
#include "raymath.h"
#include "stage.h"
#include "scene.h"
#include "stage_view.h"

namespace {
struct Breed {
  const char* model;
  float walkStride, trotStride, runStride;  // m a stride, as the models are made
  float trotFrom, runFrom;                  // m/s
  float top;                                // m/s, flat out
  float length;                             // m, nose to rump
};
// (Top speeds: a border collie's and a cat's short of a sprinter's, about
// 48 km/h.)
const Breed kBreeds[] = {{"collie", 0.78f, 1.30f, 2.40f, 1.9f, 4.6f, 13.0f, 0.9f},
                         {"trailcat", 0.40f, 0.60f, 1.35f, 1.2f, 3.2f, 12.0f, 0.5f}};
struct Models {
  bool loaded = false;
  std::vector<Mesh> walk, trot, run;
  Mesh stand{}, look{}, sit{};
};
Models gModels[2];
constexpr float kEdge = 1.15f;      // m off the line, letting the rider by
constexpr float kBeside = 0.8f;     // m off the line, running close in front (straight ahead, the rider's own back hides it from the chase camera)
constexpr float kPassing = 3.2f;    // m in front, less than which it gets over
constexpr float kAccel = 5, kBrake = 8;  // m/s2
// Its errands.
constexpr float kFirstErrand = 25, kBetween = 40, kLookAgain = 3;  // s
constexpr float kErrandSpeed = 8;      // m/s: any faster, and it's all it can do to keep in front
constexpr float kChasing = 3;          // m the rider's best is up the trail: they're chasing it
constexpr float kLeastWatch = 2.5f, kMostWatch = 16;  // s sat there before the rider's by
constexpr float kSit = 1.35f;          // m off the line, sat at the trail's edge
constexpr float kStretched = 0.875f, kGathered = 1.17f;  // through the gallop: at full stretch in the air, and its feet coming down
constexpr float kLeap = 2.6f;          // m/s, into a jump

const Models& modelsOf(CompanionKind k) {
  Models& m = gModels[int(k) - 1];
  if (m.loaded) return m;
  m.loaded = true;
  const auto from = std::chrono::steady_clock::now();
  const std::string base = std::string("mam_") + kBreeds[int(k) - 1].model + "_";
  auto frames = [&](const char* gait, std::vector<Mesh>& out) {
    for (int i = 0; hasPart(base + gait + std::to_string(i)); i++) out.push_back(poseSoup(base + gait + std::to_string(i)).upload());
  };
  auto pose = [&](const char* what, Mesh& out) {
    if (hasPart(base + what)) out = poseSoup(base + what).upload();
  };
  frames("w", m.walk), frames("t", m.trot), frames("r", m.run);
  pose("stand", m.stand), pose("look", m.look), pose("sit", m.sit);
  std::printf("comes along: %s, %d models in %d ms\n", companionName(k), int(m.walk.size() + m.trot.size() + m.run.size()) + 3,
              int(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - from).count()));
  return m;
}
}  // namespace

const char* companionName(CompanionKind k) {
  return k == CompanionKind::Dog ? "Trail dog" : k == CompanionKind::Cat ? "Bobby" : "Nobody";
}

void Companion::choose(CompanionKind k) {
  kind_ = k;
  placed_ = false;
  if (k != CompanionKind::None) modelsOf(k);
}

float Companion::leadFor(float ahead, float time) {
  // (It doesn't hold a gap like a towed thing: it ranges a little.)
  const float range = 1.2f * std::sin(time * 0.31f) + 0.8f * std::sin(time * 0.83f + 1);
  if (ahead <= kNoPace / 2) return 8 + range;
  return std::clamp(7 + ahead + range, kClose, kFar);
}

void Companion::place(const Stage& st, float s, float lead) {
  lead_ = lead, v_ = 0, off_ = 0, phase_ = 0, still_ = 0, turn_ = 0;
  errand_ = Errand::None, loose_ = false, next_ = kFirstErrand;
  gait_ = Gait::Stand;
  placed_ = true;
  stand(st, s, 0);
}

void Companion::newStage(const Stage& st, float s) {
  if (!placed_) return;
  if (errand_ != Errand::None) errand_ = Errand::None, next_ = kBetween, lead_ = std::clamp(lead_, -3.0f, kFar);
  off_ = std::clamp(off_, -kEdge, kEdge), loose_ = false;
  stand(st, s, 0);
}

// Its feet on the trail, `lead_` in front of s; dt 0: there at once.
void Companion::stand(const Stage& st, float s, float dt) {
  const Road& road = st.road;
  const float at = std::clamp(s + lead_, road.first() + 1, road.last() - 1), half = kBreeds[int(kind_) - 1].length * 0.4f;
  // The line's own height on it (bridges, built features), the land's
  // beside it, where that's no drop away from the line.
  auto foot = [&](float d) {
    const RoadPoint rp = road.at(d);
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, off_));
    const float beside = std::clamp((std::fabs(off_) - 0.35f) / 0.4f, 0.0f, 1.0f);
    if (beside > 0) {
      const float g = st.terrain->surfaceAt(p.x, p.z);
      // (Up on to a bank beside it, not into it.)
      if (loose_ || (g > p.y - 0.45f && g < p.y + 1.2f)) p.y += (g - p.y) * beside;
    }
    return p;
  };
  const Vector3 fore = foot(at + half), hind = foot(at - half);
  Vector3 p = Vector3Scale(Vector3Add(fore, hind), 0.5f), f = Vector3Subtract(fore, hind);
  const float flat = std::max(0.05f, std::sqrt(f.x * f.x + f.z * f.z));
  f = {f.x / flat, std::clamp(f.y / flat, -0.6f, 0.6f), f.z / flat};
  // Its legs take up the bumps.
  const float k = dt > 0 ? 1 - std::exp(-dt * 14) : 1;
  p.y = pos_.y + (p.y - pos_.y) * (dt > 0 && std::fabs(p.y - pos_.y) < 1 ? k : 1);
  pos_ = p;
  fwd_ = Vector3{f.x, dt > 0 ? fwd_.y + (f.y - fwd_.y) * k : f.y, f.z};
}

void Companion::update(const Stage& st, float s, float speed, float ahead, float dt) {
  if (kind_ == CompanionKind::None || dt <= 0) return;
  if (!placed_) place(st, s);
  dt = std::min(dt, 0.1f);
  time_ += dt;
  if (errand_ == Errand::None && errands && !loose_ && (ahead <= kNoPace / 2 || ahead < kChasing) && speed > 0.5f && speed < kErrandSpeed && (next_ -= dt) <= 0)
    next_ = setOff(st, s, speed) ? kBetween + 25 * (0.5f + 0.5f * std::sin(time_ * 1.7f)) : kLookAgain;
  if (errand_ != Errand::None) return runErrand(st, s, speed, dt);
  const Breed& b = kBreeds[int(kind_) - 1];
  const float want = leadFor(ahead, time_) + further;
  // As fast as the rider, and a bit to put the gap right; not backwards.
  float go = std::clamp(speed + (want - lead_) * 0.55f, 0.0f, b.top);
  if (speed < 0.4f && lead_ > want - 1.5f && lead_ > kClose - 0.5f) go = 0;  // there: wait for them
  if (go < 0.35f) go = 0;
  v_ += std::clamp(go - v_, -kBrake * dt, kAccel * dt);
  lead_ += (v_ - speed) * dt;
  if (lead_ < -12) lead_ = -12, v_ = std::max(v_, std::min(speed, b.top));  // (out of sight behind: no further)
  // Over to the edge while the rider's on top of it, back on the line after
  // (sooner, the faster they're coming up on it).
  const bool passing = lead_ < kPassing + std::max(0.0f, speed - v_) * 1.2f && lead_ > -2.5f;
  // Now and then it crosses to the other side, with room to.
  if (!passing && lead_ > kClose && speed < v_ + 0.5f) side_ = std::sin(time_ * 0.11f) < 0 ? -1 : 1;
  if (passing && std::fabs(off_) > 0.2f) side_ = off_ < 0 ? -1 : 1;  // the edge it's nearest
  const float beside = kBeside * std::clamp((15 - lead_) / 4, 0.0f, 1.0f);  // (further off, it's seen over their head)
  const float over = passing ? float(side_) * kEdge : float(side_) * beside + 0.15f * std::sin(time_ * 0.45f);
  // (Only while moving, unless the rider's about to run it over.)
  if (std::fabs(off_) < kEdge + 0.05f) loose_ = false;
  const float offWas = off_;
  const float slide = (passing || loose_ ? 2.2f : 0.7f) * dt * (v_ > 0.3f || passing ? 1 : 0);
  off_ += std::clamp(over - off_, -slide, slide);
  const Vector3 faced = fwd_;
  stand(st, s, dt);
  head(faced, std::atan2(off_ - offWas, std::max(v_, 1.5f) * dt), dt);

  const float pace = std::max(v_, passing && std::fabs(over - off_) > 0.05f ? 1.0f : 0.0f);
  if (pace < 0.25f) {
    still_ += dt;
    gait_ = still_ > 9 ? Gait::Sit : still_ > 1.5f ? Gait::Look : Gait::Stand;
  } else {
    still_ = 0;
    step(pace, dt);
  }
  // Sat, it turns to watch them come.
  turn_ += std::clamp((gait_ == Gait::Sit ? 1.0f : 0.0f) - turn_, -3 * dt, 1.2f * dt);
}

// Its legs at that pace, m/s.
void Companion::step(float pace, float dt) {
  const Breed& b = kBreeds[int(kind_) - 1];
  // (Each gait held a little past where it began, so it doesn't flicker.)
  const float trot = b.trotFrom * (gait_ >= Gait::Trot ? 0.85f : 1), run = b.runFrom * (gait_ == Gait::Run ? 0.85f : 1);
  const Gait g = pace > run ? Gait::Run : pace > trot ? Gait::Trot : Gait::Walk;
  gait_ = g;
  const float stride = g == Gait::Run ? b.runStride : g == Gait::Trot ? b.trotStride : b.walkStride;
  // Faster than the models' own pace, the stride lengthens as well as quickens.
  const float own = g == Gait::Run ? b.runFrom * 1.7f : b.top;
  phase_ += pace * dt / (stride * std::max(1.0f, std::sqrt(pace / own)));
  phase_ -= std::floor(phase_);
}

// Turned from where it faced (`was`) towards where it's going: along the
// trail, as stand() leaves it, and `slope` radians to the right of that.
void Companion::head(Vector3 was, float slope, float dt) {
  const float along = std::atan2(fwd_.z, fwd_.x), now = std::atan2(was.z, was.x);
  const float yaw = now + std::remainder(along + slope - now, 2 * PI) * (1 - std::exp(-dt * 12));
  fwd_ = {std::cos(yaw), fwd_.y, std::sin(yaw)};
}

// Round on the spot, on its feet, till it faces dir.
bool Companion::turnTo(Vector3 dir, float dt) {
  const float want = std::atan2(dir.z, dir.x), now = std::atan2(fwd_.z, fwd_.x), by = std::remainder(want - now, 2 * PI);
  const float turn = std::clamp(by, -3.2f * dt, 3.2f * dt);
  fwd_ = {std::cos(now + turn), fwd_.y * std::exp(-10 * dt), std::sin(now + turn)};
  return std::fabs(by) < 0.12f;
}

// Beside the trail where there's nothing to climb: level with it, clear of
// what stands there.
bool Companion::edgeSpot(const Stage& st, float s, Perch* p) const {
  for (float at = s; at < s + 8; at += 1)
    for (int side : {side_, -side_}) {
      const float off = float(side) * kSit;
      const RoadPoint rp = st.road.at(at);
      const Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
      const float y = st.terrain->surfaceAt(q.x, q.z);
      if (std::fabs(y - rp.pos.y) > 0.2f || st.terrain->channelAt(q.x, q.z) > 0.2f || st.terrain->riverAt(q.x, q.z) > 0.2f) continue;
      bool clear = st.road.wayDist(q.x, q.z) > 0.8f;
      for (const Obstacle& o : st.course.obstacles) clear = clear && (at < o.at - 2 || at > o.at + o.length + 2);
      for (const Vector3& b : st.scenery.standing) clear = clear && std::hypot(b.x - q.x, b.z - q.z) > std::fabs(b.y) * 0.6f + 0.35f;
      if (!clear) continue;
      *p = {{q.x, y, q.z}, {at, off}, {at, off}, {at, off}, 0};
      return true;
    }
  return false;
}

// Somewhere up the trail it can be sat by the time the rider gets there.
bool Companion::setOff(const Stage& st, float s, float speed) {
  const float dash = std::min(kBreeds[int(kind_) - 1].top, std::max(speed + 5, 6.0f));
  auto intime = [&](float at) {
    const float watch = (at - s) / speed - (at - s - lead_) / (dash * 0.85f) - 1.5f;
    return at > s + lead_ + 3 && at < st.course.length - 20 && watch > kLeastWatch && watch < kMostWatch;
  };
  const float reach = std::min(70.0f, 15 + speed * 12);
  climbs_ = false;
  if (kind_ == CompanionKind::Cat)
    for (const Perch& p : st.scenery.perches)  // (the highest of them, a cat's choice)
      if (p.at.s > s && p.at.s < s + reach && intime(p.at.s) && (!climbs_ || p.height > perch_.height)) perch_ = p, climbs_ = true;
  if (!climbs_) {
    // (A while is given to coming to something to climb.)
    if (kind_ == CompanionKind::Cat && (looked_ += 1) < 15) return false;
    float at = s + lead_ + 4;
    while (at < s + reach && !intime(at)) at += 2;
    if (at >= s + reach || !edgeSpot(st, at, &perch_)) return false;
  }
  // (On the ground all round it, not by a bridge.)
  for (float at = perch_.at.s - 6; at < perch_.at.s + 12; at += 1) {
    const Vector3 p = st.road.at(at).pos;
    if (std::fabs(p.y - st.terrain->surfaceAt(p.x, p.z)) > 0.4f) return false;
  }
  looked_ = 0;
  errand_ = Errand::Dash, for_ = 0;
  return true;
}

void Companion::sitOn(const Stage& st, const Perch& p, float s) {
  perch_ = p, climbs_ = p.height > 0, placed_ = true, errand_ = Errand::Watch, loose_ = true;
  pos_ = p.p, off_ = p.at.off, lead_ = p.at.s - s, v_ = 0, turn_ = 0;
  const Vector3 r = Vector3Subtract(st.road.at(s).pos, pos_);
  fwd_ = Vector3Normalize({r.x, 0, r.z});
  still_ = for_ = 10, gait_ = Gait::Sit;
}

void Companion::goTo(const Stage& st, const Perch& p, float s) {
  place(st, s, 7 + further);
  perch_ = p, climbs_ = p.height > 0, errand_ = Errand::Dash, for_ = 0, next_ = kBetween;
}

void Companion::runErrand(const Stage& st, float s, float speed, float dt) {
  const Breed& b = kBreeds[int(kind_) - 1];
  auto ground = [&](Perch::Spot q) {
    const RoadPoint rp = st.road.at(q.s);
    const Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, q.off));
    return Vector3{p.x, st.terrain->surfaceAt(p.x, p.z), p.z};
  };
  for_ += dt;
  if (errand_ == Errand::Dash) {
    // Up the trail and, for the last few metres, over to it.
    const float left = perch_.up.s - (s + lead_), across = perch_.up.off - off_, far = std::hypot(left, across);
    if (left < -3 || for_ > 20) {  // (the rider was scrubbed on, or stopped it somehow)
      errand_ = Errand::None;
      return;
    }
    loose_ = left < 5;
    const float dash = std::min(b.top, std::max(speed + 5, 6.0f)), end = climbs_ ? kLeap : 0.6f;
    const float go = std::min(dash, std::sqrt(end * end + 2 * kBrake * 0.7f * std::max(0.0f, far - 0.1f)));
    v_ += std::clamp(go - v_, -kBrake * 1.5f * dt, kAccel * 1.6f * dt);
    const float move = std::min(v_ * dt, far);
    const float turnIn = 2.0f * std::fabs(across) + 0.5f;  // m short of it, where it leaves the line
    const float slope = left > turnIn ? 0 : std::atan2(across, std::max(left, 0.0f));
    lead_ += move * std::cos(slope) - speed * dt;
    off_ += move * std::sin(slope);
    const Vector3 was = fwd_;
    stand(st, s, dt);
    head(was, slope, dt);
    step(v_, dt);
    if (far > 0.06f + v_ * dt) return;
    for_ = 0, v_ = 0;
    if (climbs_) errand_ = Errand::Up, from_ = pos_, to_ = perch_.p;
    else errand_ = Errand::Watch, still_ = 0;
    return;
  }
  if (errand_ == Errand::Up || errand_ == Errand::Down) {
    Vector3 v;
    const float all = leapTime(from_, to_);
    pos_ = leapAt(from_, to_, for_, &v);
    const float flat = std::max(0.3f, std::hypot(v.x, v.z)), n = std::max(1e-4f, std::hypot(v.x, v.z));
    Vector3 dir{v.x / n, 0, v.z / n};
    turnTo(dir, dt * 2.5f);
    fwd_.y = std::clamp(v.y / flat, -0.9f, 0.9f) * 0.75f;
    gait_ = Gait::Run;
    // Stretched out as it springs, gathered to land.
    phase_ = kStretched + (kGathered - kStretched) * std::clamp(for_ / all, 0.0f, 1.0f);
    phase_ -= std::floor(phase_);
    const Perch::Spot& to = errand_ == Errand::Up ? perch_.at : perch_.down;
    const Perch::Spot& of = errand_ == Errand::Up ? perch_.up : perch_.at;
    const float f = std::clamp(for_ / all, 0.0f, 1.0f);
    off_ = of.off + (to.off - of.off) * f, lead_ = of.s + (to.s - of.s) * f - s;
    if (for_ < all) return;
    for_ = 0, still_ = 0, phase_ = 0;
    if (errand_ == Errand::Up) errand_ = Errand::Watch, v_ = 0;
    else errand_ = Errand::None, v_ = kLeap;  // (update brings it back to the trail, and up with them)
    return;
  }
  // Watching them come, and go by.
  lead_ = perch_.at.s - s, v_ = 0;
  const Vector3 rider = st.road.at(s).pos;
  const bool facing = turnTo({rider.x - pos_.x, 0, rider.z - pos_.z}, dt);
  pos_.y += ((climbs_ ? perch_.p.y : ground(perch_.at).y) - pos_.y) * (1 - std::exp(-dt * 14));
  if (!facing && still_ < 0.4f) {
    step(b.walkStride * 1.6f, dt);  // (its feet going round)
    gait_ = Gait::Walk;
  } else {
    still_ += dt;
    gait_ = still_ > 1.1f ? Gait::Sit : still_ > 0.35f ? Gait::Look : Gait::Stand;
  }
  const float past = s - perch_.at.s;
  if (past > 2.5f + 0.4f * speed) {
    for_ = 0;
    if (climbs_) errand_ = Errand::Down, from_ = pos_, to_ = ground(perch_.down);
    else errand_ = Errand::None;
  }
}

void Companion::draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const {
  if (kind_ == CompanionKind::None || !placed_) return;
  const float d = Vector3Distance(pos_, eye);
  if (d > (shadow ? 60 : 200)) return;
  if (!shadow) {
    const BoundingBox box{{pos_.x - 1, pos_.y - 0.3f, pos_.z - 1}, {pos_.x + 1, pos_.y + 1.3f, pos_.z + 1}};
    if (!boxInView(box, camViewProj)) return;
  }
  const Models& m = gModels[int(kind_) - 1];
  auto frame = [&](const std::vector<Mesh>& v) { return v.empty() ? &m.stand : &v[size_t(std::min(int(v.size()) - 1, int(phase_ * float(v.size()))))]; };
  const Mesh* mesh = gait_ == Gait::Walk   ? frame(m.walk)
                     : gait_ == Gait::Trot ? frame(m.trot)
                     : gait_ == Gait::Run  ? frame(m.run)
                     : gait_ == Gait::Look ? &m.look
                     : gait_ == Gait::Sit  ? &m.sit
                                           : &m.stand;
  if (!mesh->vertexCount) mesh = &m.stand;
  if (!mesh->vertexCount) return;
  Vector3 f = fwd_;
  if (turn_ > 0) {
    const float a = turn_ * 2.3f, c = std::cos(a), sn = std::sin(a);
    f = {f.x * c - f.z * sn, f.y * c, f.x * sn + f.z * c};
  }
  out.draw(*mesh, Fauna::orient(pos_, f, 0, 1));
}

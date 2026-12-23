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
  CompanionPace pace;
  float length;                             // m, nose to rump
};
// (Top speeds: a border collie's and a cat's short of a sprinter's, about
// 48 km/h.)
const Breed kBreeds[] = {{"collie", {0.78f, 1.30f, 2.40f, 1.9f, 4.6f, 13.0f}, 0.9f},
                         {"trailcat", {0.40f, 0.60f, 1.35f, 1.2f, 3.2f, 12.0f}, 0.5f}};
struct Models {
  bool loaded = false;
  CompanionPoses poses;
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
constexpr float kLeap = 2.6f;          // m/s, on from a jump
constexpr float kGather = 0.42f;       // s, crouching to one
constexpr float kRound = 3.0f, kBrisk = 5.5f;  // rad/s, stepping round on the spot; in a hurry
constexpr float kSeen = 1.25f;         // rad: the rider further round than this, sat, it gets up to follow them

const Models& modelsOf(CompanionKind k) {
  Models& m = gModels[int(k) - 1];
  if (m.loaded) return m;
  m.loaded = true;
  const auto from = std::chrono::steady_clock::now();
  const std::string base = std::string("mam_") + kBreeds[int(k) - 1].model + "_";
  // Every pose, one after another in one set.
  std::vector<Soup> soups;
  CompanionPoses& p = m.poses;
  auto one = [&](const std::string& what) {
    if (hasPart(base + what)) soups.push_back(poseSoup(base + what));
    return int(soups.size()) - 1;
  };
  auto run = [&](const std::string& what) {
    CompanionPoses::Run r{int(soups.size()), 0};
    for (; hasPart(base + what + std::to_string(r.n)); r.n++) one(what + std::to_string(r.n));
    return r;
  };
  // (The lines from standing have the stand itself at the start, and the jump at both ends.)
  auto line = [&](const char* between, const char* last) {
    const int from = one("stand");
    const CompanionPoses::Run r = run(between);
    if (r.n && *last) one(last);
    return CompanionPoses::Run{from, int(soups.size()) - from};
  };
  const char* const gaits[5] = {"w", "wt", "t", "tr", "r"};
  bool whole = true;
  for (int i = 0; i < 5; i++) p.gait[i] = run(gaits[i]), whole = whole && p.gait[i].n > 1;
  p.turn[0] = run("left"), p.turn[1] = run("right");
  p.sit = line("down", "sit"), p.sat = int(soups.size()) - 1, p.stand = p.sit.first;
  p.look = line("glance", "look");
  p.leap = line("leap", "stand");
  p.left[0] = one("sitl1"), p.left[1] = one("sitl2"), p.right[0] = one("sitr1"), p.right[1] = one("sitr2"), p.tail = one("sittail");
  whole = whole && p.turn[0].n > 1 && p.turn[1].n > 1 && p.sit.n > 2 && p.look.n > 2;
  std::vector<const Soup*> all;
  for (const Soup& q : soups) all.push_back(&q);
  if (whole) p.set = Soup::uploadMorph(all), p.count = int(soups.size());
  std::printf("comes along: %s, %d poses in %d ms\n", companionName(k), int(soups.size()),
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
  lead_ = lead, v_ = 0, off_ = 0, still_ = 0, about_ = false, lift_ = 0;
  errand_ = Errand::None, loose_ = false, next_ = kFirstErrand;
  body_.snap(CompanionBody::Act::Stand);
  placed_ = true;
  stand(st, s, 0);
}

void Companion::newStage(const Stage& st, float s) {
  if (!placed_) return;
  if (errand_ != Errand::None) errand_ = Errand::None, next_ = kBetween, lead_ = std::clamp(lead_, -3.0f, kFar);
  off_ = std::clamp(off_, -kEdge, kEdge), loose_ = about_ = false, lift_ = 0;
  if (!body_.going()) body_.snap(CompanionBody::Act::Stand);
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
  float go = std::clamp(speed + (want - lead_) * 0.55f, 0.0f, b.pace.top);
  if (speed < 0.4f && lead_ > want - 1.5f && lead_ > kClose - 0.5f) go = 0;  // there: wait for them
  if (go < 0.35f) go = 0;
  // (Sat, or turned to the rider, it has first to get up and come round.)
  lift_ *= std::exp(-20 * dt);
  const bool away = go > 0 || lead_ < kPassing;
  const bool ready = !about_ && (body_.going() || body_.standing() || body_.leaping());
  if (!ready) go = 0;
  v_ += std::clamp(go - v_, -kBrake * dt, kAccel * dt);
  lead_ += (v_ - speed) * dt;
  // Out of sight behind: no further (and if the rider was put on along the trail, there at once).
  if (lead_ < -12 && ready) lead_ += std::max(0.0f, speed - v_) * dt;
  if (lead_ < -40) lead_ = -12;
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
  const float slide = (passing || loose_ ? 2.2f : 0.7f) * dt * (ready && (v_ > 0.3f || passing) ? 1 : 0);
  off_ += std::clamp(over - off_, -slide, slide);
  const Vector3 faced = fwd_;
  stand(st, s, dt);
  using Act = CompanionBody::Act;
  const float pace = ready ? std::max(v_, passing && std::fabs(over - off_) > 0.05f ? 1.0f : 0.0f) : 0;
  if (pace >= 0.25f) {
    still_ = 0;
    head(faced, std::atan2(off_ - offWas, std::max(v_, 1.5f) * dt), dt);
    act(Act::Go, pace, 0, dt);
    return;
  }
  // Stopped: it stands, looks round for them, and after a while comes round
  // and sits to watch them come.
  still_ += dt;
  const Vector3 along = fwd_;
  fwd_ = {faced.x, along.y, faced.z};
  if (away) {
    still_ = 0;
    if (ready || body_.sat() || body_.looking() || !about_) act(Act::Stand, 0, 0, dt);
    else about_ = !stepRound(along, 0.3f, kBrisk, dt);
    return;
  }
  const Vector3 rider = Vector3Subtract(st.road.at(s).pos, pos_);
  if (still_ < 1.5f) act(Act::Stand, 0, 0, dt);
  else if (still_ < 5) act(Act::Look, 0, 0, dt);
  else {
    about_ = true;
    if (body_.sitting()) body_.lookTo(std::remainder(std::atan2(rider.z, rider.x) - std::atan2(fwd_.z, fwd_.x), 2 * PI)), act(Act::Sit, 0, 0, dt);
    else if (stepRound(rider, 0.25f, kRound, dt)) act(Act::Sit, 0, 0, dt);
  }
}

void Companion::act(CompanionBody::Act a, float pace, float round, float dt) {
  body_.step(poses(), kBreeds[int(kind_) - 1].pace, a, pace, round, dt);
}

const CompanionPoses& Companion::poses() const {
  static const CompanionPoses none;
  return kind_ == CompanionKind::None ? none : gModels[int(kind_) - 1].poses;
}

Companion::Gait Companion::gait() const {
  if (body_.going()) return body_.goal() >= 3 ? Gait::Run : body_.goal() >= 2 ? Gait::Trot : Gait::Walk;
  if (body_.leaping()) return Gait::Run;
  return body_.turning() ? Gait::Walk : body_.sat() ? Gait::Sit : body_.looking() ? Gait::Look : Gait::Stand;
}

// Turned from where it faced (`was`) towards where it's going: along the
// trail, as stand() leaves it, and `slope` radians to the right of that.
void Companion::head(Vector3 was, float slope, float dt) {
  const float along = std::atan2(fwd_.z, fwd_.x), now = std::atan2(was.z, was.x);
  const float yaw = now + std::clamp(std::remainder(along + slope - now, 2 * PI) * (1 - std::exp(-dt * 12)), -5.5f * dt, 5.5f * dt);
  fwd_ = {std::cos(yaw), fwd_.y, std::sin(yaw)};
}

Vector3 Companion::watching() const {
  const float yaw = std::atan2(fwd_.z, fwd_.x) + body_.head();
  return {std::cos(yaw), 0, std::sin(yaw)};
}

bool Companion::stepRound(Vector3 dir, float near, float fastest, float dt) {
  using Act = CompanionBody::Act;
  const float now = std::atan2(fwd_.z, fwd_.x), by = std::remainder(std::atan2(dir.z, dir.x) - now, 2 * PI);
  // (Under way, it goes on till it's square on.)
  if (std::fabs(by) < (body_.turning() ? 0.05f : near)) {
    if (body_.standing()) return true;
    act(Act::Stand, 0, 0, dt);
    return false;
  }
  // Nearly there, slower; and only once it has begun to step.
  const float rate = std::min(fastest, 0.5f + 5 * std::fabs(by));
  const float turn = body_.turning() ? std::clamp(by, -rate * dt, rate * dt) : 0;
  fwd_ = {std::cos(now + turn), fwd_.y * std::exp(-10 * dt), std::sin(now + turn)};
  act(Act::Turn, 0, body_.turning() ? turn : by, dt);
  return false;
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
  const float dash = std::min(kBreeds[int(kind_) - 1].pace.top, std::max(speed + 5, 6.0f));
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
  pos_ = p.p, off_ = p.at.off, lead_ = p.at.s - s, v_ = 0, lift_ = 0, about_ = false;
  const Vector3 r = Vector3Subtract(st.road.at(s).pos, pos_);
  fwd_ = Vector3Normalize({r.x, 0, r.z});
  still_ = for_ = 10;
  body_.snap(CompanionBody::Act::Sit);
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
    const float dash = std::min(b.pace.top, std::max(speed + 5, 6.0f)), end = 0.6f;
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
    act(CompanionBody::Act::Go, v_, 0, dt);
    if (far > 0.06f + v_ * dt) return;
    for_ = 0, v_ = 0;
    if (climbs_) errand_ = Errand::Up, for_ = -kGather, from_ = pos_, to_ = perch_.p;
    else errand_ = Errand::Watch, still_ = 0;
    return;
  }
  using Act = CompanionBody::Act;
  if (errand_ == Errand::Up || errand_ == Errand::Down) {
    fly(errand_ == Errand::Up ? perch_.up : perch_.at, errand_ == Errand::Up ? perch_.at : perch_.down, s, dt);
    if (for_ < leapTime(from_, to_)) return;
    for_ = 0, still_ = 0;
    if (errand_ == Errand::Up) errand_ = Errand::Watch, v_ = 0;
    else errand_ = Errand::None, v_ = kLeap;  // (update brings it back to the trail, and up with them)
    return;
  }
  // Watching them come; as they go by it gets up, and is off after them.
  lead_ = perch_.at.s - s, v_ = 0;
  lift_ *= std::exp(-20 * dt);
  fwd_.y *= std::exp(-10 * dt);
  pos_.y += ((climbs_ ? perch_.p.y : ground(perch_.at).y) - pos_.y) * (1 - std::exp(-dt * 14));
  const Vector3 rider = Vector3Subtract(st.road.at(s).pos, pos_);
  const float by = std::remainder(std::atan2(rider.z, rider.x) - std::atan2(fwd_.z, fwd_.x), 2 * PI);
  const float past = s - perch_.at.s;
  if (past > 0 && (std::fabs(by) > kSeen || past > 3 || about_)) {
    // Up, round to where it's going, and down.
    about_ = true;
    if (!body_.standing() && !body_.turning()) return act(Act::Stand, 0, 0, dt);
    const Vector3 on = climbs_ ? Vector3Subtract(ground(perch_.down), pos_) : st.road.at(perch_.at.s).forward;
    if (!stepRound(on, 0.2f, kBrisk, dt)) return;
    about_ = false;
    if (climbs_) errand_ = Errand::Down, for_ = -kGather, from_ = pos_, to_ = ground(perch_.down);
    else errand_ = Errand::None, for_ = 0;
    return;
  }
  if (body_.sitting()) {
    // (Its head goes round with them, and if they're too far round for that, all of it.)
    still_ = std::fabs(by) > kSeen ? still_ + dt : 0;
    body_.lookTo(by);
    return act(still_ > 1.5f ? Act::Stand : Act::Sit, 0, 0, dt);
  }
  if (stepRound(rider, 0.25f, kRound, dt)) act(Act::Sit, 0, 0, dt);
}

void Companion::fly(const Perch::Spot& of, const Perch::Spot& to, float s, float dt) {
  Vector3 v;
  const float all = leapTime(from_, to_), f = std::clamp(for_ / all, 0.0f, 1.0f);
  // Down into its crouch first, looking at where it's going.
  const float crouch = std::clamp(1 + (for_ + 0.1f) / (kGather - 0.1f), 0.0f, 1.0f);
  if (!body_.leap(poses(), 0, dt)) for_ = -kGather;
  // Off, stretched, its hind legs drawn up, and its forefeet down first.
  const float at[] = {0, 0.12f, 0.40f, 0.72f, 1};
  int i = 0;
  while (i < 3 && f > at[i + 1]) i++;
  const float along = for_ <= 0 ? CompanionBody::kCrouched * crouch * crouch * (3 - 2 * crouch) : CompanionBody::kCrouched + float(i) + (f - at[i]) / (at[i + 1] - at[i]);
  if (body_.leaping()) body_.leap(poses(), along, 0);
  pos_ = leapAt(from_, to_, for_, &v);
  // Turned the way it's going, and pitched along its path.
  const float now = std::atan2(fwd_.z, fwd_.x), by = std::remainder(std::atan2(v.z, v.x) - now, 2 * PI);
  const float yaw = now + std::clamp(by, -4 * dt, 4 * dt);
  const float slope = for_ <= 0 ? 0 : std::clamp(v.y / std::max(0.3f, std::hypot(v.x, v.z)), -0.7f, 0.7f) * std::min(1.0f, (1 - f) * 4);
  fwd_ = {std::cos(yaw), fwd_.y + (slope - fwd_.y) * (1 - std::exp(-dt * 14)), std::sin(yaw)};
  lift_ = std::fabs(std::sin(std::atan(fwd_.y))) * kBreeds[int(kind_) - 1].length * 0.26f;
  off_ = of.off + (to.off - of.off) * f, lead_ = of.s + (to.s - of.s) * f - s;
}

Matrix Companion::where() const { return Fauna::orient({pos_.x, pos_.y + lift_, pos_.z}, fwd_, 0, 1); }

void Companion::draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const {
  if (kind_ == CompanionKind::None || !placed_) return;
  const float d = Vector3Distance(pos_, eye);
  if (d > (shadow ? 60 : 200)) return;
  if (!shadow) {
    const BoundingBox box{{pos_.x - 1, pos_.y - 0.3f, pos_.z - 1}, {pos_.x + 1, pos_.y + 1.3f, pos_.z + 1}};
    if (!boxInView(box, camViewProj)) return;
  }
  const CompanionPoses& p = poses();
  if (p.set.vertexCount) out.drawMorph(p.set, body_.mix(p), where());
}

#include "companion.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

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
  gait_ = Gait::Stand;
  placed_ = true;
  stand(st, s, 0);
}

void Companion::newStage(const Stage& st, float s) {
  if (placed_) stand(st, s, 0);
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
      if (std::fabs(g - p.y) < 0.45f) p.y += (g - p.y) * beside;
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
  const float slide = (passing ? 2.2f : 0.7f) * dt * (v_ > 0.3f || passing ? 1 : 0);
  off_ += std::clamp(over - off_, -slide, slide);
  stand(st, s, dt);

  const float pace = std::max(v_, passing && std::fabs(over - off_) > 0.05f ? 1.0f : 0.0f);
  if (pace < 0.25f) {
    still_ += dt;
    gait_ = still_ > 9 ? Gait::Sit : still_ > 1.5f ? Gait::Look : Gait::Stand;
  } else {
    still_ = 0;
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
  // Sat, it turns to watch them come.
  turn_ += std::clamp((gait_ == Gait::Sit ? 1.0f : 0.0f) - turn_, -3 * dt, 1.2f * dt);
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

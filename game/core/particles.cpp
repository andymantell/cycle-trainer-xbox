#include "particles.h"
#include "rut.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "obstacle.h"
#include "scenery.h"
#include "stage.h"
#include "stage_view.h"
#include "wake.h"

namespace {

Color mixc(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto m = [&](unsigned char x, unsigned char y) { return (unsigned char)std::lround(float(x) + (float(y) - float(x)) * t); };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), 255};
}

Color hexc(unsigned v) { return {(unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v, 255}; }

// The air's own motion before the one wind (--wind old): a light breeze, gusting.
Vector3 windAt(float clock) {
  const float gust = 0.55f + 0.45f * std::sin(clock * 0.31f) * std::sin(clock * 0.17f + 1.3f);
  return {0.9f * gust, 0, 0.35f * gust};
}

// Leaves on the turn, and the blossom.
const unsigned kAutumnLeaves[] = {0xc8742a, 0xd99a3a, 0xa8521f, 0x8a3f1c, 0xe0b04a, 0x7a5a2a, 0xb8862e};
const unsigned kSpringLeaves[] = {0x7a6040, 0x8c7048, 0x6a5236, 0x9a8458};  // last year's, off the floor
const unsigned kPetals[] = {0xf6c9d4, 0xf9dde4, 0xf2b8c8, 0xfdf0f3};

// Emitters, each owed its fraction of a particle from frame to frame.
enum { kEDust, kEMud, kESnow, kESand, kESplash, kEMist, kELeaves, kEAmbient };

}  // namespace

Particles::Kick Particles::kickAt(const Stage& st, float s) {
  Kick k;
  if (!st.terrain) return k;
  const Terrain& t = *st.terrain;
  const RoadPoint rp = st.road.at(s);
  // Through a ford's water: spray, whatever the bike.
  float waterY = -1e9f;
  if (t.channelAt(rp.pos.x, rp.pos.z, &waterY) > 0.5f && waterY > rp.pos.y - 0.25f) {
    k.splash = 1, k.waterY = waterY;
    return k;
  }
  if (st.course.bike != Bike::Mtb) return k;
  // Through a puddle standing in the mud: a smaller, muddier splash.
  const float pool = t.poolLevelAt(s);
  if (pool > -1e8f) {
    k.splash = 0.6f, k.waterY = pool, k.puddle = true;
    k.mud = std::max(0.5f, t.mudAt(s));
    return k;
  }
  TrackGround g = trackGround(st, s);
  // (Humps shaped from the trail's own earth or snow throw up what it does.)
  if (g.depth <= 0)
    if (const Obstacle* o = obstacleAt(st.course, s); o && (o->kind == ObstacleKind::Rollers || o->kind == ObstacleKind::Whoops || o->kind == ObstacleKind::Tabletop))
      g = trackGround(st, o->at - 1.5f);
  if (g.depth <= 0) return k;  // a bridge, an obstacle
  const Biome& b = biome(st.course.biome);
  const float mud = st.terrain->mudAt(s);
  switch (b.id) {
    case BiomeId::Canyon:
    case BiomeId::Savanna:
    case BiomeId::Provence:
    case BiomeId::Tuscany: k.dust = 1; break;
    case BiomeId::Volcano: k.dust = 0.5f; break;  // (fine pumice dust off the hero dirt)
    case BiomeId::Alpine:
    case BiomeId::Sakura: k.dust = 0.25f * (1 - mud); break;  // dry gravelly paths
    case BiomeId::Winter: k.snow = 1; break;
    case BiomeId::Dunes: k.sand = 1; break;
    case BiomeId::Rainforest: k.mud = std::max(0.45f, mud); break;
    case BiomeId::Autumn: k.leaves = 1; break;
    case BiomeId::Spring: k.leaves = 0.35f; break;
    default: break;
  }
  if (b.id != BiomeId::Rainforest && mud > 0.2f) k.mud = mud, k.dust = 0;
  return k;
}

int Particles::take(int e, float rate, float dt) {
  owed_[e] += rate * dt;
  const int n = int(owed_[e]);
  owed_[e] -= float(n);
  return std::min(n, kMax - int(live_.size()));
}

void Particles::emitBike(const Stage& st, const Rolling& bike, float dt) {
  if (!bike.on || bike.speed < 1.0f) return;
  const float v = bike.speed;
  const Kick k = kickAt(st, bike.rear);
  const RoadPoint rp = st.road.at(bike.rear);
  const Vector3 fwd = rp.forward, right = rp.right, up{0, 1, 0};
  Vector3 wheel = rp.pos;
  if (st.course.bike == Bike::Mtb && k.splash <= 0) {
    wheel.y = TyreTracks::trailTopAt(st, bike.rear);
    if (gRuts) wheel.y = std::max(wheel.y, rutGround(st, bike.rear).bed);
  }
  auto at = [&](float back, float side, float h) {
    return Vector3Add(Vector3Add(Vector3Add(wheel, Vector3Scale(fwd, -back)), Vector3Scale(right, side)), Vector3Scale(up, h));
  };
  const float pace = std::clamp(v / 8.0f, 0.0f, 1.5f);
  const Color ground = trackGround(st, bike.rear).tint;
  auto add = [&](P p) { live_.push_back(p); };

  // Dust: soft puffs off the rear tyre, paler than the ground, hanging and
  // spreading behind.
  for (int i = take(kEDust, 26 * k.dust * pace, dt); i > 0; i--) {
    P p;
    p.kind = kPuff;
    p.pos = at(r(0.0f, 0.2f), r(-0.1f, 0.1f), r(0.03f, 0.12f));
    p.vel = {-fwd.x * v * r(0.1f, 0.3f) + right.x * r(-0.5f, 0.5f), r(0.25f, 0.8f), -fwd.z * v * r(0.1f, 0.3f) + right.z * r(-0.5f, 0.5f)};
    p.size0 = r(0.06f, 0.12f), p.size1 = r(0.45f, 0.9f);
    p.life = r(1.6f, 2.8f), p.alpha = r(0.16f, 0.28f) * k.dust;
    p.col = mixc(ground, hexc(0xddd0bc), 0.4f);
    p.drag = 2.2f, p.gravity = 0.05f;
    p.rot = r(0, 6.28f), p.spin = r(-0.6f, 0.6f);
    add(p);
  }
  // Powder snow: a bright plume, quickly gone.
  for (int i = take(kESnow, 34 * k.snow * pace, dt); i > 0; i--) {
    P p;
    p.kind = u() < 0.75f ? kPuff : kFleck;
    p.pos = at(r(0.0f, 0.25f), r(-0.08f, 0.08f), r(0.02f, 0.1f));
    p.vel = {-fwd.x * v * r(0.1f, 0.35f) + right.x * r(-0.6f, 0.6f), r(0.5f, 1.6f), -fwd.z * v * r(0.1f, 0.35f) + right.z * r(-0.6f, 0.6f)};
    if (p.kind == kPuff) {
      p.size0 = r(0.04f, 0.08f), p.size1 = r(0.3f, 0.55f), p.life = r(0.8f, 1.4f), p.alpha = r(0.3f, 0.45f);
      p.drag = 2.6f, p.gravity = 0.3f;
    } else {
      p.size0 = p.size1 = r(0.008f, 0.02f), p.life = 1.5f, p.drag = 0.6f, p.gravity = 9.8f;
    }
    p.col = hexc(0xf3f6fb);
    p.rot = r(0, 6.28f);
    add(p);
  }
  // Sand: a low plume and grains thrown back.
  for (int i = take(kESand, 30 * k.sand * pace, dt); i > 0; i--) {
    P p;
    p.kind = u() < 0.55f ? kPuff : kFleck;
    p.pos = at(r(0.0f, 0.2f), r(-0.08f, 0.08f), r(0.02f, 0.08f));
    p.vel = {-fwd.x * v * r(0.15f, 0.4f) + right.x * r(-0.4f, 0.4f), r(0.3f, 1.2f), -fwd.z * v * r(0.15f, 0.4f) + right.z * r(-0.4f, 0.4f)};
    if (p.kind == kPuff) {
      p.size0 = r(0.05f, 0.1f), p.size1 = r(0.3f, 0.6f), p.life = r(1.0f, 1.8f), p.alpha = r(0.15f, 0.25f);
      p.drag = 2.4f, p.gravity = 0.15f;
    } else {
      p.size0 = p.size1 = r(0.005f, 0.011f), p.life = 1.5f, p.drag = 0.4f, p.gravity = 9.8f;
    }
    p.col = mixc(ground, hexc(0xe8d2a6), 0.3f);
    p.rot = r(0, 6.28f);
    add(p);
  }
  // Mud: clods and drops flicked up off the back of the rear tyre, falling
  // in arcs behind.
  for (int i = take(kEMud, 70 * k.mud * pace, dt); i > 0; i--) {
    P p;
    p.kind = kFleck;
    p.pos = at(r(0.05f, 0.35f), r(-0.04f, 0.04f), r(0.08f, 0.5f));
    p.vel = {-fwd.x * v * r(0.05f, 0.45f) + right.x * r(-0.7f, 0.7f), r(1.0f, 3.6f), -fwd.z * v * r(0.05f, 0.45f) + right.z * r(-0.7f, 0.7f)};
    // (Carried on with the bike's own speed at first: the tyre flings them.)
    p.vel = Vector3Add(p.vel, Vector3Scale(fwd, v * 0.6f));
    p.size0 = p.size1 = r(0.007f, 0.022f);
    p.life = 2.0f, p.drag = 0.3f, p.gravity = 9.8f;
    p.col = mixc(hexc(0x3a2e24), ground, r(0.0f, 0.35f));
    p.wet = 0.55f;
    p.rot = r(0, 6.28f);
    add(p);
  }
  // A ford: sheets of spray off both wheels, and a mist over them.
  if (k.splash > 0) {
    const float waterY = k.waterY;
    const float wpace = std::clamp(v / 5.0f, 0.0f, 1.6f);
    for (int i = take(kESplash, 170 * k.splash * wpace, dt); i > 0; i--) {
      P p;
      p.kind = kFleck;
      const float side = u() < 0.5f ? -1.0f : 1.0f;
      const float along = u() < 0.5f ? 0.0f : -1.1f;  // (the front wheel's or the rear's)
      p.pos = at(along + r(-0.15f, 0.15f), side * r(0.02f, 0.08f), 0);
      p.pos.y = waterY + 0.02f;
      p.vel = Vector3Add(Vector3Scale(right, side * r(0.6f, 2.4f)), Vector3Scale(fwd, v * r(0.0f, 0.4f)));
      p.vel.y = r(1.0f, 3.2f);
      p.size0 = p.size1 = r(0.006f, 0.016f);
      p.life = 1.5f, p.drag = 0.4f, p.gravity = 9.8f;
      p.col = k.puddle ? mixc(hexc(0x6a5a48), hexc(0xb8b0a4), u()) : hexc(0xe2ecf0), p.alpha = 0.8f, p.wet = 1;
      add(p);
    }
    for (int i = take(kEMist, (k.puddle ? 0.0f : 22.0f) * wpace, dt); i > 0; i--) {
      P p;
      p.kind = kPuff;
      p.pos = at(r(-1.1f, 0.1f), r(-0.3f, 0.3f), 0);
      p.pos.y = waterY + r(0.1f, 0.4f);
      p.vel = {right.x * r(-0.6f, 0.6f), r(0.2f, 0.6f), right.z * r(-0.6f, 0.6f)};
      p.size0 = r(0.08f, 0.15f), p.size1 = r(0.4f, 0.7f), p.life = r(0.6f, 1.1f), p.alpha = r(0.12f, 0.2f);
      p.drag = 2.5f, p.gravity = 0;
      p.col = hexc(0xf2f6f8), p.wet = 0.3f;
      p.rot = r(0, 6.28f);
      add(p);
    }
  }
  // Leaves off the woodland floor, lifted and tumbling back down.
  for (int i = take(kELeaves, 5 * k.leaves * pace, dt); i > 0; i--) {
    P p;
    p.kind = kLeaf;
    p.pos = at(r(-0.2f, 0.3f), r(-0.25f, 0.25f), 0.04f);
    p.vel = {-fwd.x * v * 0.15f + right.x * r(-0.9f, 0.9f), r(0.8f, 2.0f), -fwd.z * v * 0.15f + right.z * r(-0.9f, 0.9f)};
    p.size0 = p.size1 = r(0.025f, 0.045f);
    p.life = 10, p.drag = 2.2f, p.gravity = 0;
    p.col = st.course.biome == BiomeId::Spring ? hexc(kSpringLeaves[rng_() % 4]) : hexc(kAutumnLeaves[rng_() % 7]);
    p.rot = r(0, 6.28f), p.spin = r(-3, 3), p.flip = r(0, 6.28f), p.flipRate = r(3, 8);
    p.settle = true;
    add(p);
  }
}

// Around the camera: autumn leaves, or cherry blossom, coming down on the wind.
void Particles::emitAmbient(const Stage& st, Vector3 eye, float dt, float clock) {
  const BiomeId b = st.course.biome;
  const bool autumn = b == BiomeId::Autumn, blossom = b == BiomeId::Sakura;
  if (!autumn && !blossom) return;
  int want = autumn ? 70 : 140;
  // (The one wind: more come down as a gust goes through; and they are let
  // go up the wind, to be about the camera on their way down.)
  Vector2 from{0, 0};
  if (gOneWind) {
    want = int(float(want) * (0.6f + 0.8f * windGust(wind_, eye.x, eye.z, clock)));
    const float drift = 3 * windSpeeds(wind_, &st.wind, eye.x, eye.z, clock).y;
    from = {-wind_.toward.x * std::min(drift, 14.0f), -wind_.toward.y * std::min(drift, 14.0f)};
  }
  int have = 0;
  for (const P& p : live_) have += p.settle && p.life > 50;
  // (At most a few a frame, so they don't all arrive at once.)
  int n = std::min(want - have, std::max(1, int(want * dt / 3.0f) + 1));
  n = std::min(n, kMax - int(live_.size()));
  const Terrain& t = *st.terrain;
  for (int i = 0; i < n; i++) {
    P p;
    p.kind = kLeaf;
    const float x = eye.x + from.x + r(-24, 24), z = eye.z + from.y + r(-24, 24);
    p.pos = {x, t.heightAt(x, z) + (autumn ? r(3, 16) : r(2, 7)), z};
    p.vel = {0, -1, 0};
    p.size0 = p.size1 = autumn ? r(0.025f, 0.045f) : r(0.01f, 0.016f);
    p.life = 99;  // (ambient: until it lands or drifts out of reach: step)
    p.drag = autumn ? 1.6f : 1.2f;
    p.col = autumn ? hexc(kAutumnLeaves[rng_() % 7]) : hexc(kPetals[rng_() % 4]);
    p.rot = r(0, 6.28f), p.spin = r(-2, 2), p.flip = r(0, 6.28f), p.flipRate = r(2, 6);
    p.settle = true;
    live_.push_back(p);
  }
}

void Particles::step(const Stage& st, Vector3 eye, float dt, float clock) {
  const Terrain& t = *st.terrain;
  const Vector3 before = windAt(clock);
  size_t keep = 0;
  for (size_t i = 0; i < live_.size(); i++) {
    P p = live_[i];
    p.age += dt;
    const float dx = p.pos.x - eye.x, dz = p.pos.z - eye.z;
    bool gone = p.age > p.life || dx * dx + dz * dz > (p.life > 50 ? 40.0f * 40.0f : 70.0f * 70.0f);
    if (!gone && p.rest > 0) {
      p.rest += dt;
      gone = p.rest > 1.0f;  // (lies a moment, then is part of the litter)
    } else if (!gone) {
      // Towards the air's own motion (a leaf: falling through it at its own
      // pace), and gravity.
      Vector3 wind = before;
      if (gOneWind) {
        // (Stiller near the ground, by half at the foot of the grass.)
        const Vector2 w = windSpeeds(wind_, &st.wind, p.pos.x, p.pos.z, clock);
        const float up = std::clamp((p.pos.y - t.heightAt(p.pos.x, p.pos.z)) / 12, 0.0f, 1.0f);
        const float sp = (0.5f + 0.5f * std::min(up * 6, 1.0f)) * (w.y + (w.x - w.y) * up);
        wind = {wind_.toward.x * sp, 0, wind_.toward.y * sp};
      }
      Vector3 air = wind;
      if (p.kind == kLeaf) air.y = -(0.6f + 0.5f * std::fabs(std::sin(p.flip)));
      if (p.kind == kPuff) air = Vector3Scale(wind, 0.6f);
      const float k = std::min(p.drag * dt, 1.0f);
      p.vel = Vector3Add(p.vel, Vector3Scale(Vector3Subtract(air, p.vel), k));
      p.vel.y -= p.gravity * dt;
      p.pos = Vector3Add(p.pos, Vector3Scale(p.vel, dt));
      if (p.kind == kLeaf) {
        // The flutter: side to side as it swings down.
        const float sw = std::cos(p.age * p.flipRate * 0.5f) * 0.5f * dt;
        p.pos.x += sw * std::cos(p.rot), p.pos.z += sw * std::sin(p.rot);
        p.flip += p.flipRate * dt;
      }
      p.rot += p.spin * dt;
      const float g = t.heightAt(p.pos.x, p.pos.z) + 0.02f;
      if (p.pos.y < g) {
        if (p.settle) p.pos.y = g, p.rest = 1e-3f;
        else if (p.kind == kPuff) p.pos.y = g, p.vel.y = std::max(p.vel.y, 0.0f);
        else gone = true;  // into the mud, the sand, the stream
      }
    }
    if (!gone) live_[keep++] = p;
  }
  live_.resize(keep);
}

void Particles::update(const Stage& st, const Rolling& bike, Vector3 eye, float dt, float clock) {
  if (!st.terrain || dt <= 0) return;
  dt = std::min(dt, 0.1f);
  wind_ = stageWind(st, bike.front);
  emitBike(st, bike, dt);
  emitAmbient(st, eye, dt, clock);
  step(st, eye, dt, clock);
}

void Particles::warm(const Stage& st, const Rolling& bike, Vector3 eye, float clock) {
  clear();
  // Two and a half seconds; the ambient leaves spread through their fall.
  for (int i = 0; i < 75; i++) update(st, bike, eye, 1.0f / 30.0f, clock - 2.5f + float(i) / 30.0f);
  for (P& p : live_)
    if (p.life > 50 && p.rest <= 0) p.pos.y -= r(0.0f, 8.0f) * (st.course.biome == BiomeId::Autumn ? 1.0f : 0.4f);
}

void Particles::put(FrameView& f, Vector3 eye) {
  out_.clear();
  std::vector<std::pair<float, size_t>> order;
  order.reserve(live_.size());
  for (size_t i = 0; i < live_.size(); i++) {
    const Vector3 d = Vector3Subtract(live_[i].pos, eye);
    order.push_back({Vector3DotProduct(d, d), i});
  }
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& o : order) {
    const P& p = live_[o.second];
    const float a = std::clamp(p.age / std::max(p.life, 1e-3f), 0.0f, 1.0f);
    float size = p.size0, alpha = p.alpha;
    if (p.kind == kPuff) {
      size = p.size0 + (p.size1 - p.size0) * std::sqrt(a);
      alpha *= std::pow(1.0f - a, 1.5f) * std::min(1.0f, p.age / 0.12f);
    }
    if (p.rest > 0) size *= std::max(0.0f, 1.0f - p.rest);
    if (alpha < 0.01f || size < 0.002f) continue;
    ParticleInstance q{};
    q.pos[0] = p.pos.x, q.pos[1] = p.pos.y, q.pos[2] = p.pos.z;
    q.size = size;
    q.col[0] = p.col.r / 255.0f, q.col[1] = p.col.g / 255.0f, q.col[2] = p.col.b / 255.0f, q.col[3] = alpha;
    q.misc[0] = p.rot;
    q.misc[1] = float(p.kind);
    q.misc[2] = p.kind == kLeaf ? std::max(0.15f, std::fabs(std::cos(p.flip))) : 1.0f;
    q.misc[3] = p.wet;
    out_.push_back(q);
  }
  f.particles = out_.empty() ? nullptr : out_.data();
  f.particleCount = int(out_.size());
}

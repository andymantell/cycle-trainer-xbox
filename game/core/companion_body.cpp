#include "companion_body.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr float kDownIn = 0.75f, kUpIn = 0.5f;     // s, to sit and to get up
constexpr float kLookIn = 0.7f, kLookFar = 0.8f;   // s, to look round; how far along its line (the end is right over its back)
constexpr float kSlide = 6;                        // gaits a second (walk to trot is two)
constexpr float kIntoStride = 0.16f, kOutOfStride = 0.24f, kIntoTurn = 0.12f, kIntoLeap = 0.14f, kOffLanding = 0.18f;  // s
constexpr float kAbsorb = 0.09f, kRecover = 0.30f;  // s: a landing taken up, and up from it

float ease(float t) { return t * t * (3 - 2 * t); }
float toward(float a, float b, float by) { return a + std::clamp(b - a, -by, by); }
}  // namespace

void CompanionBody::snap(Act a) {
  cur_ = {}, from_ = {};
  cur_.u = a == Act::Sit ? 1.0f : 0.0f;
  fade_ = 0, goal_ = 0, head_ = headGoal_ = 0, tail_ = 0, idle_ = 0;
}

void CompanionBody::fadeTo(const Clip& c, float secs) {
  from_ = cur_, cur_ = c, fade_ = fadeFor_ = secs;
}

// A fade is from one pair of poses to another: not while one's going on, or
// while it's between two gaits (that takes four).
bool CompanionBody::settled(float dt) {
  if (fade_ > 0) return false;
  if (cur_.kind == Clip::Cycle) {
    const float at = std::round(cur_.g);
    cur_.g = toward(cur_.g, at, 14 * dt);
    return std::fabs(cur_.g - at) < 1e-4f;
  }
  return true;
}

bool CompanionBody::leap(const CompanionPoses&, float at, float dt) {
  if (cur_.kind == Clip::Track && cur_.line == Leaping) {
    fade_ = std::max(0.0f, fade_ - dt);
    cur_.u = std::max(cur_.u, at);
    return true;
  }
  if (cur_.kind == Clip::Track && cur_.u > 0) return false;
  if (!settled(dt)) {
    fade_ = std::max(0.0f, fade_ - dt);
    return false;
  }
  Clip c;
  c.line = Leaping, c.u = at;
  if (standing()) cur_ = c;
  else fadeTo(c, kIntoLeap);
  return true;
}

void CompanionBody::step(const CompanionPoses& p, const CompanionPace& b, Act a, float pace, float round, float dt) {
  fade_ = std::max(0.0f, fade_ - dt);

  // The gait for that pace (each held a little past where it began, so that it doesn't flicker).
  if (a == Act::Go) {
    auto from = [&](float at, float node) { return pace > at * (goal_ >= node ? 0.85f : 1.0f); };
    goal_ = from(b.runFrom * 1.5f, 4) ? 4.0f : from(b.runFrom, 3) ? 3.0f : from(b.trotFrom, 2) ? 2.0f : 0.0f;
  }
  // The legs, whether it's coming into a stride or out of one.
  auto stride = [&](Clip& c) {
    if (c.kind != Clip::Cycle) return;
    const float at[5] = {b.walkStride, (b.walkStride + b.trotStride) / 2, b.trotStride, (b.trotStride + b.runStride) / 2, b.runStride};
    const int i = std::clamp(int(c.g), 0, 3);
    const float metres = at[i] + (at[i + 1] - at[i]) * (c.g - float(i));
    // Faster than the models' own pace, the stride lengthens as well as quickens.
    const float own = c.g >= 3 ? b.runFrom * 1.7f : b.top;
    c.phase += pace * dt / (metres * std::max(1.0f, std::sqrt(pace / own)));
    c.phase -= std::floor(c.phase);
  };
  stride(cur_);
  if (fade_ > 0) stride(from_);

  // Sat: its head after what it's watching, and its tail's tip.
  const bool staying = a == Act::Sit && cur_.kind == Clip::Track && cur_.line == Sitting && cur_.u >= 1;
  idle_ = staying ? idle_ + dt : 0;
  const float want = staying ? std::clamp(headGoal_ / kHeadRound, -1.0f, 1.0f) : 0;
  head_ += std::clamp((want - head_) * (1 - std::exp(-dt * 9)), -4.5f * dt, 4.5f * dt);
  if (!staying) head_ = toward(head_, 0, 2.5f * dt);
  const float flick = std::max(0.0f, std::sin(idle_ * 0.37f)) * (0.5f - 0.5f * std::cos(idle_ * 2.3f));
  tail_ = toward(tail_, staying ? flick : 0, (staying ? 1.5f : 8.0f) * dt);

  if (cur_.kind == Clip::Track) {
    if (cur_.line == Leaping) {
      if (cur_.u >= kDown) {
        // Landed: on at a run, or taken up by its legs and still.
        if (a == Act::Go && fade_ <= 0) {
          Clip c;
          c.kind = Clip::Cycle, c.g = goal_ = 3, c.phase = 0.60f;  // (its forefeet just down)
          fadeTo(c, kOffLanding);
          return;
        }
        cur_.u += dt / (cur_.u < kDown + 1 ? kAbsorb : kRecover);
        if (cur_.u >= float(p.leap.n - 1)) cur_.line = Sitting, cur_.u = 0;
      } else if (fade_ <= 0) {
        cur_.u = 0, cur_.line = Sitting;  // (a jump thought better of)
      }
      return;
    }
    const bool on = (a == Act::Sit && cur_.line == Sitting) || (a == Act::Look && cur_.line == Looking);
    if (cur_.u <= 0 && !on && (a == Act::Sit || a == Act::Look)) {
      cur_.line = a == Act::Sit ? Sitting : Looking;
      return;
    }
    if (cur_.u > 0 || on) {
      if (fade_ > 0) return;
      if (on) cur_.u = std::min(cur_.line == Looking ? kLookFar : 1.0f, cur_.u + dt / (cur_.line == Sitting ? kDownIn : kLookIn));
      // (Getting up, its tail and its head come first.)
      else if (cur_.line == Looking || (tail_ <= 0 && std::fabs(head_) <= 0.5f)) cur_.u = std::max(0.0f, cur_.u - dt / (cur_.line == Sitting ? kUpIn : kLookIn * 0.6f));
      return;
    }
  }
  // Standing, or in its stride.
  if (a == Act::Go) {
    if (cur_.kind == Clip::Cycle) {
      if (fade_ <= 0) cur_.g = toward(cur_.g, goal_, kSlide * dt);
    } else if (settled(dt)) {
      Clip c;
      c.kind = Clip::Cycle, c.g = goal_;
      fadeTo(c, kIntoStride);
    }
  } else if (a == Act::Turn) {
    if (cur_.kind == Clip::Turning) {
      const int way = round > 0 ? 1 : round < 0 ? 0 : cur_.way;
      if (way == cur_.way) {
        cur_.phase += std::fabs(round) / kTurnStep;
        cur_.phase -= std::floor(cur_.phase);
      } else if (settled(dt)) {
        Clip c;
        c.kind = Clip::Turning, c.way = way;
        fadeTo(c, kIntoTurn);
      }
    } else if (settled(dt)) {
      Clip c;
      c.kind = Clip::Turning, c.way = round > 0 ? 1 : 0;
      fadeTo(c, kIntoTurn);
    }
  } else if (cur_.kind != Clip::Track && settled(dt)) {
    fadeTo({}, cur_.kind == Clip::Cycle ? kOutOfStride : kIntoTurn * 1.5f);
  }
}

void CompanionBody::add(const CompanionPoses& p, const Clip& c, float w, float* weights) {
  auto round = [&](CompanionPoses::Run r, float phase, float k) {
    const float f = phase * float(r.n);
    const int i = int(f) % r.n;
    weights[r.first + i] += k * (1 - (f - std::floor(f)));
    weights[r.first + (i + 1) % r.n] += k * (f - std::floor(f));
  };
  auto along = [&](CompanionPoses::Run r, float at) {
    const float f = std::clamp(at, 0.0f, float(r.n - 1));
    const int i = std::min(int(f), r.n - 2);
    weights[r.first + i] += w * (1 - (f - float(i)));
    weights[r.first + i + 1] += w * (f - float(i));
  };
  if (c.kind == Clip::Cycle) {
    const int i = std::clamp(int(c.g), 0, 3);
    const float t = c.g - float(i);
    round(p.gait[i], c.phase, w * (1 - t));
    if (t > 0) round(p.gait[i + 1], c.phase, w * t);
  } else if (c.kind == Clip::Turning) {
    round(p.turn[c.way], c.phase, w);
  } else if (c.line == Leaping) {
    along(p.leap, c.u);
  } else {
    const CompanionPoses::Run r = c.line == Sitting ? p.sit : p.look;
    along(r, ease(c.u) * float(r.n - 1));
  }
}

PoseMix CompanionBody::mix(const CompanionPoses& p, int* wanted) const {
  PoseMix m;
  if (wanted) *wanted = 0;
  if (p.count <= 0) return m;
  std::vector<float> w(size_t(p.count), 0.0f);
  const float t = fade_ > 0 ? ease(fade_ / fadeFor_) : 0;
  add(p, cur_, 1 - t, w.data());
  if (t > 0) add(p, from_, t, w.data());
  // Sat, its head and its tail are moved by as much as they'd be from the
  // sit itself, whatever the rest of it is doing.
  auto besides = [&](int pose, float k) { w[size_t(pose)] += k, w[size_t(p.sat)] -= k; };
  if (head_ != 0) {
    const int* side = head_ > 0 ? p.right : p.left;
    const float h = std::fabs(head_) * 2;
    besides(side[0], h < 1 ? h : 2 - h);
    if (h > 1) besides(side[1], h - 1);
  }
  if (tail_ > 0) besides(p.tail, tail_);
  // The heaviest four.
  m.w[0] = 0;
  int n = 0;
  for (int i = 0; i < p.count; i++) {
    if (std::fabs(w[size_t(i)]) < 1e-4f) continue;
    n++;
    int at = 0;
    while (at < 4 && std::fabs(w[size_t(i)]) <= std::fabs(m.w[at])) at++;
    for (int k = 3; k > at; k--) m.pose[k] = m.pose[k - 1], m.w[k] = m.w[k - 1];
    if (at < 4) m.pose[at] = i, m.w[at] = w[size_t(i)];
  }
  if (wanted) *wanted = n;
  // The first has whatever the others leave, so it must be the one below 0, if any is.
  for (int k = 1; k < 4; k++)
    if (m.w[k] < 0) std::swap(m.w[0], m.w[k]), std::swap(m.pose[0], m.pose[k]);
  m.w[0] = 1 - m.w[1] - m.w[2] - m.w[3];
  return m;
}

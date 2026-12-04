#include "ride.h"

#include <algorithm>
#include <cmath>

void Ride::step(const Course& c, float watts, float dt, const RideParams& p, float rpm) {
  power = watts;
  float g = feltGrade(c.gradeAt(s), p.difficulty) / 100.0f;
  float theta = std::atan(g);
  const float G = 9.81f;
  // Power over speed is unbounded at a standstill, so the force is capped as
  // if at kCreep. Low enough that any pedalling creeps up a steep climb, as
  // a real bike does (35 W moves 82 kg up 6% at about 0.7 m/s); at 1 m/s
  // the rider stood still until the power beat the hill at walking pace.
  constexpr float kCreep = 0.3f;
  float vEff = std::max(v, kCreep);
  float drive = watts / vEff;
  float resist = p.mass * G * (std::sin(theta) + p.crr * std::cos(theta)) + 0.5f * p.rho * p.cda * v * v;
  v = std::clamp(v + (drive - resist) / p.mass * dt, 0.0f, 25.0f);
  float h0 = c.heightAt(s);
  s += v * dt;
  climbed += std::max(0.0f, c.heightAt(s) - h0);
  distance += v * dt;
  time += dt;
  work += watts * dt;
  // Cadence: what a climber spins, lower on the steep bits; freewheeling
  // when there's no power.
  float target = watts > 5 ? std::clamp(92.0f - feltGrade(c.gradeAt(s), p.difficulty) * 1.6f, 62.0f, 98.0f) : 0.0f;
  if (v < 0.3f) target = 0;
  if (rpm >= 0) cadence = rpm;  // the trainer's own
  else cadence += (target - cadence) * std::min(1.0f, dt * 2.0f);
  crank += cadence / 60.0f * 6.2831853f * dt;
  wheel += v / 0.34f * dt;
}

float FakeTrainer::power(const Course& c, const Ride& r) const {
  float wobble0 = 8.0f * std::sin(r.time * 0.9f);
  if (const Segment* seg = ftp > 0 ? c.segmentAt(r.s) : nullptr; seg && seg->target != 0)
    return std::max(0.0f, (seg->target < 0 ? 2.5f : seg->target / 100) * ftp + wobble0);
  float g = c.gradeAt(r.s);
  float steep = std::clamp(g - 6.0f, 0.0f, 4.0f) * 8.0f;
  float easy = g < -1.5f ? std::clamp(-g * 30.0f, 0.0f, target * 0.8f) : 0.0f;  // soft-pedal downhill
  float wobble = 12.0f * std::sin(r.time * 0.7f) + 6.0f * std::sin(r.time * 2.3f + 1.0f);
  return std::max(0.0f, target + steep - easy + wobble);
}

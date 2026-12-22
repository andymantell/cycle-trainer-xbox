#include "rider_dirt.h"

#include <algorithm>
#include <cmath>

namespace {
float lin(unsigned char c) {
  const float s = c / 255.0f;
  return s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f);
}
Vector3 lin(Color c) { return {lin(c.r), lin(c.g), lin(c.b)}; }
Vector3 mix(Vector3 a, Vector3 b, float t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
}  // namespace

void RiderDirt::ride(const Ground& g, float metres, float seconds) {
  metres = std::max(metres, 0.0f), seconds = std::max(seconds, 0.0f);
  // What lands this stretch: mud up to all of him, deeper mud faster and
  // further (thin mud only ever spatters); dust and snow only so far.
  const float wetGround = std::clamp(std::max(g.mud, g.splash > 0 && g.puddle ? 0.5f : 0.0f), 0.0f, 1.0f);
  const float mudMost = 0.35f + 0.65f * wetGround;
  const float dry = std::clamp(std::max(g.dust, 0.7f * g.snow), 0.0f, 1.0f) * (1 - std::clamp(g.soaked, 0.0f, 1.0f));
  float added = 0, addedDust = 0;
  if (wetGround > 0 && amount < mudMost)
    added = std::min(mudMost - amount, (mudMost - amount) * (1 - std::exp(-metres * wetGround * 0.693f / kMudMetres)));
  if (dry > 0 && amount + added < kDustMost * dry)
    addedDust = (kDustMost * dry - amount - added) * (1 - std::exp(-metres * dry * 2.0f / kDustMetres));
  const float more = added + addedDust;
  if (more > 0) {
    // It takes the colour of what was added, by its share of the whole.
    // Mud: the trail's own earth, darker; dust: paler than the ground it
    // rose from; snow: white.
    const Vector3 earth = lin(g.tint);
    // (Mud is brown whatever the trail's photo makes of it, grey peat
    // and all: most of the way to a wet peat's brown as light as it is.)
    Vector3 mudCol = mix(earth, Vector3{0.045f, 0.032f, 0.022f}, 0.35f);
    const float l = 0.2126f * mudCol.x + 0.7152f * mudCol.y + 0.0722f * mudCol.z;
    mudCol = mix(mudCol, Vector3{l * 1.55f, l * 0.95f, l * 0.55f}, 0.7f);
    const Vector3 dustCol = g.snow > g.dust ? Vector3{0.85f, 0.88f, 0.92f} : mix(earth, Vector3{0.72f, 0.63f, 0.50f}, 0.45f);
    const Vector3 in = mix(mudCol, dustCol, addedDust / more);
    const float share = more / std::max(amount + more, 1e-4f);
    colour = mix(colour, in, share);
    dust += (addedDust / more - dust) * share;
    wet += ((added > 0 ? 1.0f : 0.0f) * (added / more) - wet) * std::min(1.0f, share * 3);
    amount += more;
  }
  // Wet mud dries on (and stays wet in the rain, or while more lands).
  if (added <= 0) wet = std::max(std::max(wet - seconds / kDrySeconds, 0.6f * g.rain), 0.0f);
  if (wetGround > 0.2f) wet = std::max(wet, wetGround);
  // And it comes off: flaking away over clean ground, washed by the rain
  // and by a ford (which also wets what stays).
  // (Not while riding on through mud: what the rain takes, the wheels
  // put back.)
  float off = 0;
  if (more <= 0) off += metres / kShedMetres + seconds * std::clamp(g.rain, 0.0f, 1.0f) / kWashSeconds;
  if (g.splash > 0 && !g.puddle && g.mud <= 0) off += metres * 0.02f, wet = 1;
  amount = std::clamp(amount - off, 0.0f, 1.0f);
}

Vector4 RiderDirt::shade() const {
  const float dark = 1 - 0.35f * wet * (1 - dust);
  return {colour.x * dark, colour.y * dark, colour.z * dark, std::clamp(amount, 0.0f, 1.0f)};
}

Vector4 RiderDirt::lie() const {
  return {wet * (1 - dust), 0.10f + 0.60f * dust, 0.95f - 0.40f * dust, 0};
}

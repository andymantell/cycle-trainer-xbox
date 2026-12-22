#include "feel.h"

#include <algorithm>
#include <cmath>

#include "course.h"

float groundCrr(Surface s, float mud, bool puddle) {
  float crr = bikeCrr(Bike::Mtb);  // packed dirt
  switch (s) {
    case Surface::Tarmac: crr = 0.008f; break;
    case Surface::Wood: crr = 0.009f; break;
    case Surface::Dirt: break;
    case Surface::Rock: crr = 0.014f; break;
    case Surface::Leaves: crr = 0.015f; break;
    case Surface::Gravel: crr = 0.016f; break;
    case Surface::Snow: crr = 0.019f; break;
    case Surface::Sand: crr = 0.022f; break;
    case Surface::Mud: crr = 0.022f; break;
    case Surface::Ford: return 0.05f;
  }
  if (s == Surface::Wood) return crr;  // over the mud, not in it
  mud = std::clamp(mud, 0.0f, 1.0f);
  if (mud > 0) crr = std::max(crr, bikeCrr(Bike::Mtb) + 0.031f * mud);
  return puddle ? std::max(crr, 0.042f) : crr;
}

float feltCrr(int level, float ground) {
  const float dirt = bikeCrr(Bike::Mtb);
  if (level <= kFeelOff) return dirt;
  return level == kFeelGentle ? dirt + (ground - dirt) * 0.5f : ground;
}

float easeCrr(float crr, float want, float metres) {
  return want + (crr - want) * std::exp(-std::max(0.0f, metres) / 1.2f);
}

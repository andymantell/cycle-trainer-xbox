#include "ground_cache.h"

#include <algorithm>
#include <cmath>

bool gGroundCache = true;
bool gGroundWhole = false;
float gGroundRide = 0;

const std::vector<GroundPlan::Piece>& GroundPlan::plan(float x, float z, float lookX, float lookZ, bool floor, long share) {
  pieces_.clear();
  const float len = std::hypot(lookX, lookZ), ahead = len > 1e-3f ? kGroundAhead / std::max(len, 0.3f) : 0.0f;  // (lookX, lookZ: of a unit view; easing off as it looks down)
  for (int k = kGroundRings - 1; k >= 0; k--) {
    const float t = texel(k);
    // (In doubles: a long stage's far end is millions of the finest texels from the origin.)
    const auto snap = [&](float v) { return int(std::floor(double(v) / double(t) / kGroundSnap + 0.5)) * kGroundSnap; };
    const int half = kGroundTexels / 2;
    const int to[2] = {snap(x + lookX * ahead * float(half) * t), snap(z + lookZ * ahead * float(half) * t)};
    int* c = centre_[k];
    if (held_[k].empty() || std::abs(to[0] - c[0]) >= kGroundStir * kGroundSnap || std::abs(to[1] - c[1]) >= kGroundStir * kGroundSnap) c[0] = to[0], c[1] = to[1];
    Rect want{c[0] - half, c[1] - half, c[0] + half, c[1] + half};
    if (floor && hasFloor(k)) {
      const int reach = int(kGroundFloorReach / t) / kGroundSnap * kGroundSnap;
      if (reach < 2 * half) {
        // (Still in the same steps, or it would nibble at itself every frame.)
        const auto stepped = [&](float v) { return int(std::floor(double(v) / double(t) / (kGroundStir * kGroundSnap) + 0.5)) * kGroundStir * kGroundSnap; };
        const int cx = stepped(x), cz = stepped(z);
        want = {std::max(want.x0, cx - reach), std::max(want.z0, cz - reach), std::min(want.x1, cx + reach), std::min(want.z1, cz + reach)};
      }
    }
    Rect& r = held_[k];
    r = {std::max(r.x0, want.x0), std::max(r.z0, want.z0), std::min(r.x1, want.x1), std::min(r.z1, want.z1)};
    if (r.empty()) {
      // Afresh, from under the camera outwards.
      const int side = std::min(half, int(std::sqrt(double(std::max(share, 0L))) * 0.5)) / kGroundSnap * kGroundSnap;
      r = Rect{};
      if (side <= 0) continue;
      const int cx = snap(x), cz = snap(z);
      r = {std::max(cx - side, want.x0), std::max(cz - side, want.z0), std::min(cx + side, want.x1), std::min(cz + side, want.z1)};
      if (r.empty()) { r = Rect{}; continue; }
      pieces_.push_back({k, r});
      share -= r.area();
    }
    // Then out on the side with furthest to go, as long as there's any share left.
    for (;;) {
      const int gap[4] = {r.x0 - want.x0, want.x1 - r.x1, r.z0 - want.z0, want.z1 - r.z1};
      const int s = int(std::max_element(gap, gap + 4) - gap);
      if (gap[s] <= 0) break;
      const int len = s < 2 ? r.z1 - r.z0 : r.x1 - r.x0;
      const int wide = int(std::min(long(gap[s]), share / std::max(len, 1))) / kGroundSnap * kGroundSnap;
      if (wide <= 0) break;
      Rect p = r;
      if (s == 0) p.x1 = r.x0, p.x0 = r.x0 -= wide;
      if (s == 1) p.x0 = r.x1, p.x1 = r.x1 += wide;
      if (s == 2) p.z1 = r.z0, p.z0 = r.z0 -= wide;
      if (s == 3) p.z0 = r.z1, p.z1 = r.z1 += wide;
      pieces_.push_back({k, p});
      share -= p.area();
    }
  }
  return pieces_;
}

void GroundPlan::wear(float dx, float dz) {
  for (int k = 0; k < kGroundRings; k++) {
    const float by[2] = {std::fabs(dx), std::fabs(dz)};
    int cut[2];
    for (int a = 0; a < 2; a++) {
      worn_[k][a] += by[a] / texel(k) / kGroundSnap;
      cut[a] = int(worn_[k][a]);
      worn_[k][a] -= float(cut[a]);
    }
    if (held_[k].empty()) continue;
    held_[k].x1 -= cut[0] * kGroundSnap, held_[k].z1 -= cut[1] * kGroundSnap;
  }
}

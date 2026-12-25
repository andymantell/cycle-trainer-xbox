// The kept ground's strips (core/ground_cache.h): every map always whole
// over the rectangle it says it holds, with no texel drawn twice for
// nothing, in a frame's share, wherever the camera goes.
#include "ground_cache.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int failed = 0;
#define CHECK(ok, ...) \
  do { \
    if (!(ok)) failed++, std::printf("FAIL %s:%d: ", __FILE__, __LINE__), std::printf(__VA_ARGS__), std::printf("\n"); \
  } while (0)

// What each texel of a map (in kGroundSnap blocks) was last drawn as: its
// place in the world, as the texture would hold it.
constexpr int kBlocks = kGroundTexels / kGroundSnap;
struct Held {
  std::vector<std::pair<int, int>> at = std::vector<std::pair<int, int>>(size_t(kBlocks * kBlocks), {1 << 30, 0});
  static int wrap(int b) { return ((b % kBlocks) + kBlocks) % kBlocks; }
  std::pair<int, int>& of(int bx, int bz) { return at[size_t(wrap(bz) * kBlocks + wrap(bx))]; }
};

int main() {
  static_assert(kGroundTexels % kGroundSnap == 0);
  for (const bool floor : {false, true}) {
    GroundPlan plan;
    std::vector<Held> maps(kGroundRings);
    long most = 0, riding = 0;
    int wholeAt = -1;
    float x = 4210.3f, z = -3987.7f;
    float lx = 0, lz = 0;
    for (int f = 0; f < 700; f++) {
      // (Looking where it goes and swinging to and fro, with a nod every frame.)
      const float way = 0.6f * std::sin(float(f) * 0.03f) + 0.002f * float(f % 2);
      lx = 0.95f * std::cos(way), lz = 0.95f * std::sin(way);
      if (f > 200) x += 0.27f * std::cos(float(f) * 0.01f), z += 0.27f * std::sin(float(f) * 0.013f);
      if (f == 500) x -= 900;  // a jump
      long drawn = 0;
      for (const auto& p : plan.plan(x, z, lx, lz, floor, kGroundShare)) {
        CHECK(p.at.area() > 0, "an empty piece");
        CHECK(p.at.x0 % kGroundSnap == 0 && p.at.x1 % kGroundSnap == 0 && p.at.z0 % kGroundSnap == 0 && p.at.z1 % kGroundSnap == 0, "a piece off the grid");
        drawn += p.at.area();
        for (int bz = p.at.z0 / kGroundSnap; bz < p.at.z1 / kGroundSnap; bz++)
          for (int bx = p.at.x0 / kGroundSnap; bx < p.at.x1 / kGroundSnap; bx++) maps[size_t(p.ring)].of(bx, bz) = {bx, bz};
      }
      CHECK(drawn <= kGroundShare, "%ld texels in a frame", drawn);
      most = std::max(most, drawn);
      if (f > 250 && f < 500) riding = std::max(riding, drawn);
      bool whole = true;
      for (int k = 0; k < kGroundRings; k++) {
        const auto& r = plan.held(k);
        CHECK(r.x1 - r.x0 <= kGroundTexels && r.z1 - r.z0 <= kGroundTexels, "map %d wider than it is", k);
        long wrong = 0;
        for (int bz = r.z0 / kGroundSnap; bz < r.z1 / kGroundSnap; bz++)
          for (int bx = r.x0 / kGroundSnap; bx < r.x1 / kGroundSnap; bx++) wrong += maps[size_t(k)].of(bx, bz) != std::pair<int, int>{bx, bz};
        CHECK(wrong == 0, "map %d holds %ld blocks it hasn't drawn (frame %d)", k, wrong, f);
        // Whole: out to its reach ahead and to its side, or the floor's.
        const float t = GroundPlan::texel(k), R = t * kGroundTexels * 0.5f, slack = t * kGroundSnap * 3 + 0.1f;
        const auto holds = [&](float px, float pz) { return px > float(r.x0) * t && px < float(r.x1) * t && pz > float(r.z0) * t && pz < float(r.z1) * t; };
        float far = R * (1 + kGroundAhead * 0.6f) - slack;
        if (floor && GroundPlan::hasFloor(k)) far = std::min(far, kGroundFloorReach * 0.9f);
        whole = whole && holds(x, z) && holds(x + std::cos(way) * std::min(far, R), z + std::sin(way) * std::min(far, R));
      }
      if (whole && wholeAt < 0) wholeAt = f;
      if (f == 60 || f == 199 || f == 499 || f == 699) CHECK(whole, "not whole by frame %d", f);
    }
    std::printf("floor %d: whole after %d frames; at most %ld texels a frame, %ld riding at 0.27 m a frame\n", int(floor), wholeAt + 1, most, riding);
    // (Standing still, nothing; as if riding, about as much as a ride.)
    CHECK(plan.plan(x, z, lx, lz, floor, kGroundShare).empty(), "drawn anew standing still");
    long worn = 0;
    for (int f = 0; f < 60; f++) {
      plan.wear(0.22f, 0.15f);
      for (const auto& p : plan.plan(x, z, lx, lz, floor, kGroundShare)) worn += p.at.area();
    }
    CHECK(worn / 60 > 100000 && worn / 60 < kGroundShare, "%ld texels a frame as if riding", worn / 60);
    // All at once, for a still.
    plan.forget();
    plan.plan(x, z, lx, lz, floor, 1L << 30);
    CHECK(plan.plan(x, z, lx, lz, floor, 1L << 30).empty(), "not whole at once");
  }
  if (!failed) std::printf("ok\n");
  return failed ? 1 : 0;
}

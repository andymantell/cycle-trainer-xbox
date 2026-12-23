// The sun's shadow maps hold still: their texel grids stay where they were
// on the land as the camera moves, and all but where they were as the sun
// turns a little (a morning's or an evening's, every metre ridden).
#include <cmath>
#include <cstdio>

#include "cascades.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      failures++;                                      \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

// Where a point lands in its texel of map i, 0..1 each way.
static Vector2 inTexel(const Cascades& c, int i, Vector3 p, int size) {
  const Vector3 q = Vector3Transform(p, c.viewProj[i]);
  const float x = (q.x * 0.5f + 0.5f) * float(size), y = (q.y * 0.5f + 0.5f) * float(size);
  return {x - std::floor(x), y - std::floor(y)};
}

int main() {
  constexpr int kSize = 2048;
  // How far (texels, at most) the grid moves under a point near the rider
  // from one frame to the next.
  auto worst = [&](bool anchored, float turnPerStep, int map) {
    float keep[2] = {}, most = 0;
    Vector3 anchor[kCascades]{};
    Vector2 was{};
    for (int k = 0; k < 60; k++) {
      const float s = float(k) * 0.25f, a = 0.6f + turnPerStep * float(k / 4);
      Camera3D cam{};
      cam.position = {1400 + s, 60, -900};
      cam.target = {cam.position.x + 12, 58.5f, -900};
      cam.up = {0, 1, 0};
      cam.fovy = 55;
      const Vector3 sun = Vector3Normalize({std::cos(a), 0.4f + a * 0.1f, std::sin(a)});
      const Cascades c = cascadesFor(cam, 16 / 9.0f, 0.5f, sun, {std::round(cam.position.x / 8) * 8 + 170, 56, -900}, 480, kSize, keep,
                                     anchored ? anchor : nullptr);
      for (int i = 0; i < 2; i++) keep[i] = c.radius[i];
      const Vector2 at = inTexel(c, map, {1425, 57, -896}, kSize);
      auto gap = [](float x, float y) {
        const float d = std::fabs(x - y);
        return std::fmin(d, 1 - d);
      };
      if (k > 0) most = std::fmax(most, std::fmax(gap(at.x, was.x), gap(at.y, was.y)));
      was = at;
    }
    return most;
  };
  for (int i = 0; i < kCascades; i++) {
    CHECK(worst(true, 0, i) < 0.1f, "map %d: the grid slides %.2f texels with the sun still", i, worst(true, 0, i));
    const float held = worst(true, 0.0003f, i), before = worst(false, 0.0003f, i);
    std::printf("map %d: the sun turning, the grid moves %.2f texels at most (%.2f from the origin)\n", i, held, before);
    CHECK(held < 0.35f, "map %d: the grid jumps %.2f texels as the sun turns", i, held);
    CHECK(before > held, "map %d: no better than from the origin (%.2f)", i, before);
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

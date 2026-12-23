// What the GPU leaves undrawn (geo_cull.h): never a triangle of which any
// part is in view, nor, in a shadow map, one whose shadow falls anywhere the
// camera sees, even once the camera has moved on as far as a kept map allows;
// and it does leave out what is plainly elsewhere.
#include "geo_cull.h"

#include <cmath>
#include <cstdio>
#include <random>

#include "cascades.h"
#include "view.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      if (++failures > 20) return 1;                   \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

namespace {
bool inView(const Matrix& m, Vector3 p) {
  const float x = m.m0 * p.x + m.m4 * p.y + m.m8 * p.z + m.m12, y = m.m1 * p.x + m.m5 * p.y + m.m9 * p.z + m.m13;
  const float w = m.m3 * p.x + m.m7 * p.y + m.m11 * p.z + m.m15;
  return w > 0 && std::fabs(x) <= w && std::fabs(y) <= w;
}
}  // namespace

int main() {
  std::mt19937 rng(5);
  auto u = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

  // The switch.
  CHECK(geoCullFrom("on") == kCullAll && geoCullFrom("off") == 0 && geoCullFrom("5") == 5, "--gpu-cull");

  // A run's ball holds its corners, and a mesh's last short run has one.
  {
    std::vector<float> v;  // 36 bytes each, as the renderer packs them
    std::vector<uint32_t> ix;
    for (int i = 0; i < 1000; i++) {
      for (int k = 0; k < 9; k++) v.push_back(u(-20, 20));
      ix.push_back(uint32_t(rng() % 1000));
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
    const auto balls = clusterBalls(bytes, 36, ix.data(), ix.size() - 1);
    CHECK(balls.size() == 6, "%zu runs", balls.size());
    for (size_t i = 0; i + 1 < ix.size(); i++) {
      const float* p = &v[size_t(ix[i]) * 9];
      const CullBall& b = balls[i / size_t(kClusterCorners)];
      CHECK(Vector3Distance({p[0], p[1], p[2]}, b.c) <= b.r * 1.0001f + 1e-4f, "corner %zu outside its ball", i);
    }
  }

  long kept = 0, all = 0, shadowKept = 0, shadowAll = 0, landed = 0;
  for (int round = 0; round < 60; round++) {
    Camera3D cam{};
    cam.position = {u(-500, 500), u(0, 60), u(-500, 500)};
    const float turn = u(0, 2 * PI), dip = u(-0.5f, 0.3f);
    cam.target = Vector3Add(cam.position, Vector3Scale({std::cos(turn) * std::cos(dip), std::sin(dip), std::sin(turn) * std::cos(dip)}, 9));
    cam.up = {0, 1, 0};
    cam.fovy = u(45, 75);
    cam.projection = CAMERA_PERSPECTIVE;
    const float aspect = 16.0f / 9;
    const Matrix vp = viewProjOf(cam, aspect, 0.1, 6000);
    const CullView view = cullViewOf(vp, cam.position, 1);

    const float high = u(0.12f, 1.4f), round2 = u(0, 2 * PI);  // (the sun: down to 7 degrees)
    const Vector3 sun = {std::cos(high) * std::cos(round2), std::sin(high), std::cos(high) * std::sin(round2)};
    const Cascades cs = cascadesFor(cam, aspect, 0.1f, sun, cam.position, 200, 2048, nullptr, nullptr);
    CullView maps[3];
    for (int i = 0; i < 3; i++) maps[i] = cullViewShadow(cs.viewProj[i], cam, aspect, 0.1f, sun, cs.texel[i], 1);

    // The camera a kept map may still be read by.
    Camera3D later = cam;
    const Vector3 step = Vector3Scale(Vector3Normalize({u(-1, 1), u(-1, 1), u(-1, 1)}), kSeenMove * 0.98f);
    Vector3 ahead = Vector3Subtract(cam.target, cam.position);
    ahead = Vector3Transform(ahead, MatrixRotate(Vector3Normalize({u(-1, 1), u(-1, 1), u(-1, 1)}), kSeenTurn * 0.98f * DEG2RAD));
    later.position = Vector3Add(cam.position, step), later.target = Vector3Add(later.position, ahead);
    CHECK(!seenOutgrown(cam, cam) && !seenOutgrown(cam, later), "a map given up for nothing");
    Camera3D past = cam;
    past.position.x += kSeenMove * 1.1f, past.target.x += kSeenMove * 1.1f;
    CHECK(seenOutgrown(cam, past), "a map kept past its camera");
    const Matrix lvp = viewProjOf(later, aspect, 0.1, 6000);

    for (int t = 0; t < 4000; t++) {
      const float far0 = std::pow(10.0f, u(0, 2.8f)), size = u(0.05f, 6);
      const Vector3 at = Vector3Add(cam.position, Vector3Scale(Vector3Normalize({u(-1, 1), u(-0.5f, 0.5f), u(-1, 1)}), far0));
      Vector3 c[3];
      for (auto& p : c) p = Vector3Add(at, {u(-size, size), u(-size, size), u(-size, size)});
      const CullBall b = ballRound(reinterpret_cast<const uint8_t*>(c), sizeof(Vector3), nullptr, 3);
      const bool keep = ballKept(view, b.c, b.r);
      all++, kept += keep;
      bool mapKept[3];
      for (int i = 0; i < 3; i++) mapKept[i] = ballKept(maps[i], b.c, b.r), shadowAll++, shadowKept += mapKept[i];
      for (int k = 0; k < 6; k++) {
        const float a = u(0, 1), bb = u(0, 1 - a);
        const Vector3 p = Vector3Add(Vector3Scale(c[0], a), Vector3Add(Vector3Scale(c[1], bb), Vector3Scale(c[2], 1 - a - bb)));
        CHECK(keep || !inView(vp, p), "a triangle in view left out");
        const Vector3 lit = Vector3Subtract(p, Vector3Scale(sun, std::pow(10.0f, u(-1, 2.6f))));
        if (!inView(lvp, lit)) continue;
        for (int i = 0; i < 3; i++)
          if (inView(cs.viewProj[i], p)) landed++;
        for (int i = 0; i < 3; i++) CHECK(mapKept[i] || !inView(cs.viewProj[i], p), "map %d: a shadow the camera sees left out", i);
      }
    }
  }
  std::printf("kept: %.0f%% of the view's, %.0f%% of the shadow maps'; %ld shadows looked at\n", 100.0 * double(kept) / double(all),
              100.0 * double(shadowKept) / double(shadowAll), landed);
  CHECK(landed > 1000, "too few shadows tried");
  CHECK(kept * 3 < all * 2 && shadowKept * 3 < shadowAll * 2, "hardly anything left out");

  // Without the shadows' part, or with everything out of the switch, a map keeps what is in it.
  gGeoCull = kCullAll & ~kCullUnseen;
  Camera3D cam{};
  cam.target = {1, 0, 0}, cam.up = {0, 1, 0}, cam.fovy = 60, cam.projection = CAMERA_PERSPECTIVE;
  const Cascades cs = cascadesFor(cam, 1.7f, 0.1f, Vector3Normalize({0, 1, 0.2f}), {}, 200, 2048, nullptr, nullptr);
  CHECK(cullViewShadow(cs.viewProj[2], cam, 1.7f, 0.1f, {0, 1, 0}, 0.2f, 1).sun[3] == 0, "seen asked with it off");
  std::printf(failures ? "geo_cull: %d failures\n" : "geo_cull: ok\n", failures);
  return failures ? 1 : 0;
}

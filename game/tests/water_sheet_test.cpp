// The lakes' and the sea's sheet (core/water_sheet.h), over a made-up land.
#include <cmath>
#include <cstdio>

#include "water_sheet.h"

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

namespace {

// What the sheet says at (x, z): the nearest vertex's.
Vector3 at(const Soup& s, float x, float z) {
  float best = 1e30f;
  Vector3 n{};
  for (size_t i = 0; i < s.pos.size(); i++) {
    const float d = std::hypot(s.pos[i].x - x, s.pos[i].z - z);
    if (d < best) best = d, n = s.nrm[i];
  }
  return n;
}

}  // namespace

int main() {
  // The sea from x = 600 on, off a gentle beach for z < 500 and a rock face
  // beyond; a pond 20 m across and a tarn 200 m across inland.
  WaterSheetSpec w;
  w.minX = 0, w.minZ = 0, w.maxX = 1000, w.maxZ = 1000;
  w.farX0 = -5000, w.farZ0 = -5000, w.farX1 = 5000, w.farZ1 = 5000;
  w.level = 10, w.sea = true;
  w.land = [](float x, float z) {
    const float pond = std::hypot(x - 100, z - 100) - 10, tarn = std::hypot(x - 250, z - 700) - 100;
    const float sea = (600 - x) * (z < 500 ? 0.08f : 1.5f);
    return 10 + std::min({pond * 0.5f, tarn * 0.3f, sea, 20.0f});
  };
  Soup s;
  waterSheet(w, s);
  CHECK(!s.pos.empty() && s.pos.size() % 3 == 0 && s.nrm.size() == s.pos.size(), "whole triangles, all marked");
  bool flat = true, marked = true;
  float lo = 1e9f, hi = -1e9f;
  for (size_t i = 0; i < s.pos.size(); i++) {
    flat &= s.pos[i].y == 10, marked &= s.nrm[i].y > 0.01f && s.nrm[i].y <= 1;
    lo = std::min(lo, s.pos[i].x), hi = std::max(hi, s.pos[i].x);
  }
  CHECK(flat && marked, "level, and every vertex says how open it is");
  CHECK(lo == -5000 && hi == 5000, "out to the horizon: %.0f..%.0f", lo, hi);
  const Vector3 pond = at(s, 100, 100), tarn = at(s, 250, 700), beach = at(s, 640, 250), rock = at(s, 640, 800), sea = at(s, 990, 500);
  CHECK(pond.y < 0.12f && tarn.y > 0.3f && tarn.y < 0.6f && sea.y == 1, "pond %.2f, tarn %.2f, sea %.2f open", pond.y, tarn.y, sea.y);
  CHECK(std::fabs(beach.x - 40) < 6 && std::fabs(rock.x - 40) < 6, "40 m out: %.1f, %.1f", beach.x, rock.x);
  CHECK(sea.x == kShoreFar, "far out: %.1f", sea.x);
  CHECK(beach.z > 0.9f && rock.z < 0.1f, "beach %.2f, rock %.2f", beach.z, rock.z);
  // Not over dry land: nothing drawn in the middle of it.
  bool dry = false;
  for (const Vector3& p : s.pos) dry |= p.x > 380 && p.x < 480 && p.z > 100 && p.z < 400;
  CHECK(!dry, "none under dry land");
  // A lake's own sheet: nothing past its block.
  w.alone = true, w.sea = false;
  w.minX = 100, w.maxX = 400, w.minZ = 550, w.maxZ = 850;
  Soup lake;
  waterSheet(w, lake);
  bool in = !lake.pos.empty();
  for (const Vector3& p : lake.pos) in &= p.x >= 100 && p.x <= 400 && p.z >= 550 && p.z <= 850;
  CHECK(in && std::fabs(at(lake, 250, 700).y - tarn.y) < 0.05f, "the tarn alone: %.2f open", at(lake, 250, 700).y);
  std::printf(failures ? "%d failure(s)\n" : "water_sheet_test: ok\n", failures);
  return failures ? 1 : 0;
}

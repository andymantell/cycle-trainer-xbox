// The riding HUD through the 2D layer, without a GPU: text measures as the
// font says, the HUD draws on the demo stage at 1080p and 720p and stays
// on screen, and a CPU rasteriser writes what it drew to hud_test.png
// (in the build folder) for a person to look at.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "draw2d.h"
#include "guidance.h"
#include "hud.h"
#include "paths.h"
#include "stage_demo.h"
#include "raster2d.h"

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

int main() {
  setDataRoot(TRAINER_ROOT);
  Hud hud;
  hud.load();
  CHECK(hud.font().baseSize == 72 && hud.font().glyphs.size() > 90, "font: base %d, %zu glyphs", hud.font().baseSize,
        hud.font().glyphs.size());
  ui2d::begin(1920, 1080, 1.0f / 60);
  float wide = hud.measure("WWWW", 40), thin = hud.measure("iiii", 40);
  CHECK(wide > thin * 1.5f && wide > 60 && wide < 200, "measure: WWWW %.1f, iiii %.1f", wide, thin);
  CHECK(std::fabs(hud.measure("ab", 80) - 2 * hud.measure("ab", 40)) < 2, "text scales with size");

  StageDemo demo;
  std::string err;
  DemoOptions o;
  CHECK(demo.build(o, &err), "build: %s", err.c_str());
  if (failures) return 1;
  demo.warmUp(60);
  for (int H : {1080, 720}) {
    const int W = H * 16 / 9;
    ui2d::begin(W, H, 1.0f / 60);
    HudGuide guide;
    guide.zone = 3;
    guide.hrZone = 2;
    hud.draw(demo.stage().course, demo.ride(), 0, 1, 230, "", &guide);
    const auto& v = ui2d::vertices();
    CHECK(v.size() > 3000 && v.size() % 3 == 0, "%dp: %zu vertices", H, v.size());
    float lo = 1e9f, hi = -1e9f, top = 1e9f, bottom = -1e9f;
    for (auto& p : v) lo = std::min(lo, p.x), hi = std::max(hi, p.x), top = std::min(top, p.y), bottom = std::max(bottom, p.y);
    CHECK(lo >= 0 && hi <= float(W) && top >= 0 && bottom <= float(H), "%dp: drawn from (%.0f, %.0f) to (%.0f, %.0f)", H,
          lo, top, hi, bottom);
    if (H == 1080) {
      std::string out = std::string(TEST_TMP) + "/hud_test.png";
      writeUi(out, W, H);
      std::printf("wrote %s: %.0f W, %.1f km/h, %.0f bpm\n", out.c_str(), demo.ride().power, demo.ride().v * 3.6f,
                  demo.ride().heartRate);
    }
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

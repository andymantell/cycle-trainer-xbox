// The riding HUD through the 2D layer, without a GPU: text measures as the
// font says, the HUD draws on the demo stage at 1080p and 720p and stays
// on screen, and a CPU rasteriser writes what it drew to hud_*.png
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
  CHECK(hud.font().baseSize == 80 && hud.font().glyphs.size() > 90, "font: base %d, %zu glyphs", hud.font().baseSize,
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
  // Riding free, an effort with a target, flat out with every line there can
  // be, and a rider under 14.
  Ride r = demo.ride();
  Course c = demo.stage().course;
  auto shoot = [&](const char* what, int H, const Course& on, const HudGuide& guide, const std::string& note) {
    const int W = H * 16 / 9;
    ui2d::begin(W, H, 1.0f / 60);
    hud.draw(on, r, 1, 1, 230, note, &guide);
    const auto& v = ui2d::vertices();
    CHECK(v.size() > 3000 && v.size() % 3 == 0, "%s, %dp: %zu vertices", what, H, v.size());
    float lo = 1e9f, hi = -1e9f, top = 1e9f, bottom = -1e9f;
    for (auto& p : v) lo = std::min(lo, p.x), hi = std::max(hi, p.x), top = std::min(top, p.y), bottom = std::max(bottom, p.y);
    CHECK(lo >= -0.5f && hi <= float(W) + 0.5f && top >= -0.5f && bottom <= float(H) + 0.5f, "%s, %dp: drawn from (%.0f, %.0f) to (%.0f, %.0f)", what, H, lo,
          top, hi, bottom);
    if (H != 1080) return;
    const std::string out = std::string(TEST_TMP) + "/hud_" + what + ".png";
    CHECK(writeUi(out, W, H), "writing %s", out.c_str());
    std::printf("wrote %s: %zu vertices\n", out.c_str(), v.size());
  };
  HudGuide free;
  free.zone = 3;
  free.hrZone = 2;
  for (int H : {1080, 720}) shoot("free", H, c, free, "Gear 12 of 24");
  Course hard = c;
  hard.segments = {{r.s + 400, 5, "Effort 3 of 5", true, 105}, {c.length - r.s - 400, 1, "Recover", false, 50}};
  HudGuide effort = free;
  effort.power = 228;
  effort.zone = 4;
  effort.step = {true, 134, 0.55f, true, "Recover", 50, 180};
  shoot("effort", 1080, hard, effort, "");
  hard.name = "Cherry blossom valley";
  hard.segments[0].target = -1;
  hard.segments[0].label = "Sprint 10 of 15";
  effort.cadenceHint = true;
  hud.toast("Summit! New best", "Col du Pin  \xC2\xB7  12:04, was 12:40", 5);
  for (int i = 0; i < 30; i++) shoot("full", 720, hard, effort, "Gear 12 of 24  \xC2\xB7  difficulty 60%");
  hud.ghost("0:12 ahead of your best", true);
  shoot("full", 1080, hard, effort, "Gear 12 of 24  \xC2\xB7  difficulty 60%");
  hud.toast("", "", 0);
  HudGuide young = free;
  young.young = true;
  shoot("young", 1080, c, young, "");
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

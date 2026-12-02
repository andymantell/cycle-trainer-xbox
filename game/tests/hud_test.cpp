// The riding HUD through the 2D layer, without a GPU: text measures as the
// font says, the HUD draws on the demo stage at 1080p and 720p and stays
// on screen, and a CPU rasteriser writes what it drew to hud_test.png
// (in the build folder) for a person to look at.
#include <algorithm>
#include <cmath>
#include <cstdio>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "draw2d.h"
#include "guidance.h"
#include "hud.h"
#include "paths.h"
#include "stage_demo.h"
#include "stb_image_write.h"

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

// Triangles over an image, blended as the renderer does (premultiplied by
// the atlas's coverage, nearest texel: good enough to look at).
static void raster(std::vector<uint8_t>& img, int w, int h) {
  int aw, ah, ver;
  const auto& atlas = ui2d::atlas(&aw, &ah, &ver);
  const auto& v = ui2d::vertices();
  for (size_t t = 0; t + 2 < v.size(); t += 3) {
    const Vertex2D &a = v[t], &b = v[t + 1], &c = v[t + 2];
    float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (std::fabs(area) < 1e-6f) continue;
    int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x})))), x1 = std::min(w - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
    int y0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y})))), y1 = std::min(h - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float px = float(x) + 0.5f, py = float(y) + 0.5f;
        float wa = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
        float wb = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
        float wc = 1 - wa - wb;
        if (wa < 0 || wb < 0 || wc < 0) continue;
        float u = wa * a.u + wb * b.u + wc * c.u, vv = wa * a.v + wb * b.v + wc * c.v;
        int tx = std::clamp(int(u * float(aw)), 0, aw - 1), ty = std::clamp(int(vv * float(ah)), 0, ah - 1);
        float cov = atlas[size_t(ty) * size_t(aw) + size_t(tx)] / 255.0f;
        float al = a.a / 255.0f * cov;
        uint8_t* p = &img[(size_t(y) * size_t(w) + size_t(x)) * 3];
        const uint8_t col[3] = {a.r, a.g, a.b};
        for (int i = 0; i < 3; i++) p[i] = uint8_t(p[i] * (1 - al) + col[i] * al + 0.5f);
      }
  }
}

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
      std::vector<uint8_t> img(size_t(W) * size_t(H) * 3);
      for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
          uint8_t* p = &img[(size_t(y) * size_t(W) + size_t(x)) * 3];
          p[0] = uint8_t(120 + y * 80 / H), p[1] = uint8_t(150 + y * 60 / H), p[2] = uint8_t(200 - y * 60 / H);
        }
      raster(img, W, H);
      std::string out = std::string(TEST_TMP) + "/hud_test.png";
      stbi_write_png(out.c_str(), W, H, 3, img.data(), W * 3);
      std::printf("wrote %s: %.0f W, %.1f km/h, %.0f bpm\n", out.c_str(), demo.ride().power, demo.ride().v * 3.6f,
                  demo.ride().heartRate);
    }
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

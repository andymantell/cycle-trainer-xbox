// The title card through the 2D layer, without a GPU: it fills the screen,
// stays on it at 1080p and 720p, fades as it should, and a CPU rasteriser
// writes it to title_card_test.png (in the build folder) for a person to
// look at.
#include <cmath>
#include <cstdio>
#include <string>

#include "draw2d.h"
#include "paths.h"
#include "raster2d.h"
#include "title_card.h"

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
  const std::string path = dataRoot() + "/assets/fonts/Fredoka.ttf";
  Font font = LoadFontEx(path.c_str(), 72, nullptr, 0);
  CHECK(font.baseSize == 72, "font: base %d", font.baseSize);

  for (int H : {1080, 720}) {
    const int W = H * 16 / 9;
    ui2d::begin(W, H, 1.0f / 60);
    drawTitleCard(font, "Loading...", 1);
    const auto& v = ui2d::vertices();
    CHECK(v.size() > 1000, "%dp: %zu vertices", H, v.size());
    float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
    for (const Vertex2D& q : v) x0 = std::fmin(x0, q.x), x1 = std::fmax(x1, q.x), y0 = std::fmin(y0, q.y), y1 = std::fmax(y1, q.y);
    CHECK(x0 >= -0.5f && y0 >= -0.5f && x1 <= W + 0.5f && y1 <= H + 0.5f, "%dp: drawn %.0f..%.0f x %.0f..%.0f", H, x0, x1, y0, y1);
    CHECK(x1 - x0 >= W - 1 && y1 - y0 >= H - 1, "%dp: the card covers the screen", H);
    if (H == 1080) {
      const std::string out = std::string(TEST_TMP) + "/title_card_test.png";
      CHECK(writeUi(out, W, H), "writing %s", out.c_str());
      std::printf("wrote %s\n", out.c_str());
    }
  }

  // Faded out: nothing drawn.
  ui2d::begin(1920, 1080, 1.0f / 60);
  drawTitleCard(font, "", 0);
  CHECK(ui2d::vertices().empty(), "alpha 0 draws nothing (%zu vertices)", ui2d::vertices().size());

  CHECK(titleCardAlpha(0) == 1 && titleCardAlpha(kTitleHold) == 1, "held at first");
  CHECK(std::fabs(titleCardAlpha(kTitleHold + kTitleFade / 2) - 0.5f) < 0.01f, "half way: %.2f",
        titleCardAlpha(kTitleHold + kTitleFade / 2));
  CHECK(titleCardAlpha(kTitleHold + kTitleFade) == 0 && titleCardAlpha(100) == 0, "gone after the fade");
  float prev = 2;
  bool falling = true;
  for (float t = 0; t < 3; t += 0.05f) falling = falling && titleCardAlpha(t) <= prev, prev = titleCardAlpha(t);
  CHECK(falling, "never comes back");

  UnloadFont(font);
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("title card: ok\n");
  return failures ? 1 : 0;
}

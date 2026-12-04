// Trailhead's emblem on the bridge's screen (ui.h). The plan is the SVG's:
// 100 x 100, the disc centred on (50, 50) with radius 48.
#include <math.h>

#include "ui.h"

namespace bridge {
namespace {

Colour mix(Colour a, Colour b, float t) {
  if (t < 0) t = 0;
  if (t > 1) t = 1;
  auto ch = [&](int shift) {
    float x = (float)((a >> shift) & 0xFF), y = (float)((b >> shift) & 0xFF);
    return (Colour)(x + (y - x) * t + 0.5f) << shift;
  };
  return ch(16) | ch(8) | ch(0);
}

float mesa_top(float x) {  // the far mesas' skyline
  static const float pts[][2] = {{-5, 52}, {10, 52}, {13, 42}, {30, 42}, {33, 52}, {70, 52}, {73, 46}, {105, 46}};
  for (int i = 1; i < 8; i++)
    if (x <= pts[i][0]) {
      float t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
      return pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * t;
    }
  return 46;
}

float hill_top(float x) {  // the near slope
  auto q = [](float a, float m, float b, float t) { return (1 - t) * (1 - t) * a + 2 * (1 - t) * t * m + t * t * b; };
  if (x < 52) return q(62, 50, 56, (x + 5) / 57);
  return q(56, 61, 54, (x - 52) / 53);
}

}  // namespace

void draw_emblem(Canvas& c, int cx, int cy, int r) {
  if (r < 4) return;
  const float k = (float)r / 48;  // screen pixels per plan unit
  auto sx = [&](float x) { return (int)lroundf(cx + (x - 50) * k); };
  auto sy = [&](float y) { return (int)lroundf(cy + (y - 50) * k); };
  // A column of the disc from y0 to y1 (screen), shaded from `hi` at plan
  // height p0 to `lo` at p1, in bands a few pixels tall.
  auto column = [&](int x, int y0, int y1, Colour hi, Colour lo, float p0, float p1) {
    const int band = 3;
    for (int y = y0; y < y1; y += band) {
      int h = y + band <= y1 ? band : y1 - y;
      float plan = 50 + ((float)y + h / 2.0f - (float)cy) / k;
      c.fill(Rect{(int16_t)x, (int16_t)y, 1, (int16_t)h}, mix(hi, lo, (plan - p0) / (p1 - p0)));
    }
  };
  // The sky in every column, then the sun, then the land in front of it.
  for (int x = cx - r; x <= cx + r; x++) {
    float dx = (float)(x - cx) + 0.5f, half = sqrtf(fmaxf(0, (float)(r * r) - dx * dx));
    column(x, (int)lroundf(cy - half), (int)lroundf(cy + half), 0x3A2E3A, 0xE9925A, 2, 98);
  }
  c.circle(sx(64), sy(38), (int)lroundf(12 * k), 0xFBD77A);
  for (int x = cx - r; x <= cx + r; x++) {
    float dx = (float)(x - cx) + 0.5f, half = sqrtf(fmaxf(0, (float)(r * r) - dx * dx));
    int top = (int)lroundf(cy - half), bot = (int)lroundf(cy + half);
    float plan_x = 50 + dx / k;
    int mesa = sy(mesa_top(plan_x)), hill = sy(hill_top(plan_x));
    if (mesa < top) mesa = top;
    if (hill < top) hill = top;
    if (mesa < hill && mesa < bot) column(x, mesa, hill < bot ? hill : bot, 0xD5683A, 0xB34E2A, 42, 100);
    if (hill < bot) column(x, hill, bot, 0xC0612E, 0x7E3315, 52, 100);
  }
  // The singletrack: dots along its curves, narrowing as it climbs, kept
  // inside the disc.
  static const float trail[4][4][2] = {
      {{32, 104}, {29, 93}, {64, 91}, {60, 81}},
      {{60, 81}, {57, 73}, {39, 76}, {41, 69}},
      {{41, 69}, {43, 63}, {53, 63}, {58, 58}},
      {{58, 58}, {60, 56.5f}, {63, 56}, {65, 55.5f}},
  };
  static const float width[4][2] = {{5, 3.2f}, {3.2f, 2}, {2, 1.3f}, {1.3f, 0.9f}};
  for (int s = 0; s < 4; s++) {
    const int steps = 6 + r / 2;
    for (int i = 0; i <= steps; i++) {
      float t = (float)i / steps, u = 1 - t;
      float a = u * u * u, b = 3 * u * u * t, cc = 3 * u * t * t, d = t * t * t;
      float x = a * trail[s][0][0] + b * trail[s][1][0] + cc * trail[s][2][0] + d * trail[s][3][0];
      float y = a * trail[s][0][1] + b * trail[s][1][1] + cc * trail[s][2][1] + d * trail[s][3][1];
      float w = width[s][0] + (width[s][1] - width[s][0]) * t;
      if (hypotf(x - 50, y - 50) > 48 - w / 2) continue;
      int rad = (int)lroundf(w / 2 * k);
      c.circle(sx(x), sy(y), rad < 1 ? 1 : rad, 0xF2D3A6);
    }
  }
  // Pines either side.
  static const float pines[4][3][2] = {
      {{18, 74}, {23, 62}, {28, 74}}, {{14, 79}, {18, 70}, {22, 79}}, {{78, 70}, {82.5f, 59}, {87, 70}}, {{83, 76}, {86.5f, 68}, {90, 76}}};
  for (auto& p : pines) c.triangle(sx(p[0][0]), sy(p[0][1]), sx(p[1][0]), sy(p[1][1]), sx(p[2][0]), sy(p[2][1]), 0x3F4A2A);
}

}  // namespace bridge

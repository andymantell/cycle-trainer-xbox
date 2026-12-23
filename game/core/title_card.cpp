#include "title_card.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace {

Color rgb(unsigned hex, float alpha) {
  return Color{uint8_t(hex >> 16), uint8_t(hex >> 8 & 0xFF), uint8_t(hex & 0xFF), uint8_t(std::clamp(alpha, 0.0f, 1.0f) * 255 + 0.5f)};
}
Color mix(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  auto m = [&](uint8_t x, uint8_t y) { return uint8_t(float(x) + (float(y) - float(x)) * t + 0.5f); };
  return Color{m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), m(a.a, b.a)};
}

// How far the last letter's ink stops short of the text's measured width
// (the gap a letter leaves after itself), so lines can be lined up on ink.
float trailingGap(const Font& font, const char* text, float size) {
  const size_t n = std::strlen(text);
  if (!n || !font.baseSize) return 0;
  const int last = static_cast<unsigned char>(text[n - 1]);
  for (const GlyphInfo& g : font.glyphs)
    if (g.value == last) return (g.advance - g.x1) * size / float(font.baseSize);
  return 0;
}

// The emblem is drawn on a 100 x 100 plan (as its SVG), the disc centred on
// (50, 50) with radius 48; to(...) puts a plan point on the screen.
struct Plan {
  Vector2 c;
  float r;
  Vector2 to(float x, float y) const { return {c.x + (x - 50) / 48 * r, c.y + (y - 50) / 48 * r}; }
};
constexpr float kDisc = 48;
float discHalf(float x) { return std::sqrt(std::max(0.0f, kDisc * kDisc - (x - 50) * (x - 50))); }

// Everything below the line top(x), inside the disc, shaded from colour
// `hi` at plan height y0 to `lo` at y1. In narrow columns, so the disc's
// edge clips it.
template <class Top>
void fillBelow(const Plan& p, Top top, Color hi, Color lo, float y0, float y1) {
  constexpr int kCols = 96;
  auto shade = [&](float y) { return mix(hi, lo, (y - y0) / (y1 - y0)); };
  for (int i = 0; i < kCols; i++) {
    float xa = 50 - kDisc + 2 * kDisc * float(i) / kCols, xb = 50 - kDisc + 2 * kDisc * float(i + 1) / kCols;
    float ta = std::max(top(xa), 50 - discHalf(xa)), tb = std::max(top(xb), 50 - discHalf(xb));
    float ba = 50 + discHalf(xa), bb = 50 + discHalf(xb);
    if (ta >= ba && tb >= bb) continue;
    ta = std::min(ta, ba), tb = std::min(tb, bb);
    DrawQuadGradient(p.to(xa, ta), p.to(xb, tb), p.to(xb, bb), p.to(xa, ba), shade(ta), shade(tb), shade(bb), shade(ba));
  }
}

// A polyline's height at x (its points in order of x).
float along(const float (*pts)[2], int n, float x) {
  if (x <= pts[0][0]) return pts[0][1];
  for (int i = 1; i < n; i++)
    if (x <= pts[i][0]) {
      float t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]);
      return pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * t;
    }
  return pts[n - 1][1];
}

Vector2 bezier(const float (&q)[4][2], float t) {
  float u = 1 - t;
  float a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
  return {a * q[0][0] + b * q[1][0] + c * q[2][0] + d * q[3][0], a * q[0][1] + b * q[1][1] + c * q[2][1] + d * q[3][1]};
}

}  // namespace

void drawEmblem(Vector2 c, float r, float alpha) {
  if (alpha <= 0 || r <= 0) return;
  const Plan p{c, r};
  // Dusk sky, the sun low over the mesas.
  fillBelow(p, [](float) { return -1e9f; }, rgb(0x3A2E3A, alpha), rgb(0xE9925A, alpha), 2, 98);
  DrawCircleV(p.to(64, 38), 12 / kDisc * r, rgb(0xFBD77A, alpha));
  // The mesas, a little hazy with distance.
  static const float mesa[][2] = {{-5, 52}, {10, 52}, {13, 42}, {30, 42}, {33, 52}, {70, 52}, {73, 46}, {105, 46}};
  fillBelow(p, [](float x) { return along(mesa, 8, x); }, rgb(0xD5683A, alpha), rgb(0xB34E2A, alpha), 42, 100);
  // The near slope: two gentle curves (the SVG's quadratic pieces).
  auto hill = [](float x) {
    auto q = [](float a, float m, float b, float t) { return (1 - t) * (1 - t) * a + 2 * (1 - t) * t * m + t * t * b; };
    if (x < 52) {
      float t = (x + 5) / 57;
      return q(62, 50, 56, t);
    }
    float t = (x - 52) / 53;
    return q(56, 61, 54, t);
  };
  fillBelow(p, hill, rgb(0xC0612E, alpha), rgb(0x7E3315, alpha), 52, 100);
  // The singletrack, narrowing as it climbs away; cut off at the disc's edge.
  static const float trail[4][4][2] = {
      {{32, 104}, {29, 93}, {64, 91}, {60, 81}},
      {{60, 81}, {57, 73}, {39, 76}, {41, 69}},
      {{41, 69}, {43, 63}, {53, 63}, {58, 58}},
      {{58, 58}, {60, 56.5f}, {63, 56}, {65, 55.5f}},
  };
  const float width[4][2] = {{5, 3.2f}, {3.2f, 2}, {2, 1.3f}, {1.3f, 0.9f}};
  const Color dust = rgb(0xF2D3A6, alpha);
  for (int s = 0; s < 4; s++) {
    constexpr int kSteps = 16;
    Vector2 prev = bezier(trail[s], 0);
    for (int i = 1; i <= kSteps; i++) {
      float t = float(i) / kSteps;
      Vector2 next = bezier(trail[s], t);
      float w = (width[s][0] + (width[s][1] - width[s][0]) * t) / kDisc * r;
      auto inside = [&](Vector2 q) { return std::hypot(q.x - 50, q.y - 50) < kDisc - w / r * kDisc / 2; };
      if (inside(prev) && inside(next)) {
        DrawLineEx(p.to(prev.x, prev.y), p.to(next.x, next.y), w, dust);
        DrawCircleV(p.to(next.x, next.y), w / 2, dust);
      }
      prev = next;
    }
  }
  // Pines either side.
  static const float pines[4][3][2] = {
      {{18, 74}, {23, 62}, {28, 74}}, {{14, 79}, {18, 70}, {22, 79}}, {{78, 70}, {82.5f, 59}, {87, 70}}, {{83, 76}, {86.5f, 68}, {90, 76}}};
  for (auto& t : pines) DrawTriangle(p.to(t[0][0], t[0][1]), p.to(t[1][0], t[1][1]), p.to(t[2][0], t[2][1]), rgb(0x3F4A2A, alpha));
  // A faint rim.
  DrawRing(c, r - std::max(1.0f, r / 96), r, 0, 360, 0, rgb(0xF4E6D0, 0.15f * alpha));
}

void drawTitleCard(const Font& font, const char* note, float alpha) {
  if (alpha <= 0) return;
  const float W = float(GetScreenWidth()), H = float(GetScreenHeight()), k = H / 1080;
  DrawQuadGradient({0, 0}, {W, 0}, {W, H}, {0, H}, rgb(0x2A2320, alpha), rgb(0x2A2320, alpha), rgb(0x14110F, alpha),
                   rgb(0x14110F, alpha));
  const Color cream = rgb(0xF4E6D0, alpha), soft = rgb(0xF4E6D0, 0.6f * alpha);
  // The emblem, then the name and the tagline beside it, the pair centred.
  // The tagline sits under the name, right-aligned to it.
  const float r = 150 * k, gap = 64 * k, nameSize = 170 * k, tagSize = 40 * k, tagSpace = 9 * k;
  char tag[64];
  std::snprintf(tag, sizeof tag, "%s", kTagline);
  for (char* q = tag; *q; q++) *q = char(std::toupper(static_cast<unsigned char>(*q)));
  const float nameW = font.baseSize ? MeasureTextEx(font, kGameName, nameSize, 0).x : 0;
  const float tagW = font.baseSize ? MeasureTextEx(font, tag, tagSize, tagSpace).x : 0;
  const float textW = std::max(nameW, tagW), total = 2 * r + gap + textW;
  const float x0 = (W - total) / 2, cy = H * 0.46f;
  drawEmblem({x0 + r, cy}, r, alpha);
  if (font.baseSize) {
    const float tx = x0 + 2 * r + gap;
    // Fredoka's default weight is light; the name is drawn heavier by
    // stamping it round a small circle.
    const float bold = nameSize * 0.022f;
    for (int i = 0; i < 12; i++) {
      const float a = float(i) * 2 * PI / 12;
      DrawTextEx(font, kGameName, {tx + bold + std::cos(a) * bold, cy - nameSize * 0.72f + std::sin(a) * bold}, nameSize, 0, cream);
    }
    // Line the tagline's last letter up with the name's (the name is
    // stamped up to `bold` either side of tx + bold).
    const float nameInkRight = tx + 2 * bold + nameW - trailingGap(font, kGameName, nameSize);
    const float tagX = nameInkRight - (tagW - trailingGap(font, tag, tagSize));
    DrawTextEx(font, tag, {tagX, cy + nameSize * 0.32f}, tagSize, tagSpace, soft);
    if (note && *note) {
      const float noteSize = 34 * k, w = MeasureTextEx(font, note, noteSize, 0).x;
      DrawTextEx(font, note, {(W - w) / 2, H - 150 * k}, noteSize, 0, soft);
    }
  }
}

void drawMenuLand(float alpha) {
  if (alpha <= 0) return;
  const float W = float(GetScreenWidth()), H = float(GetScreenHeight());
  // Each layer from its top line to the foot of the screen, in columns, in
  // units of the screen's height, x from its left edge.
  auto layer = [&](auto top, unsigned hi, unsigned lo, float y0, float y1) {
    constexpr int kCols = 120;
    const Color a = rgb(hi, alpha), b = rgb(lo, alpha);
    auto shade = [&](float y) { return mix(a, b, (y - y0) / (y1 - y0)); };
    for (int i = 0; i < kCols; i++) {
      const float xa = W * float(i) / kCols, xb = W * float(i + 1) / kCols;
      const float ta = top(xa / H), tb = top(xb / H);
      DrawQuadGradient({xa, ta * H}, {xb, tb * H}, {xb, H}, {xa, H}, shade(ta), shade(tb), shade(1), shade(1));
    }
  };
  DrawQuadGradient({0, 0}, {W, 0}, {W, 0.62f * H}, {0, 0.62f * H}, rgb(0x54465E, alpha), rgb(0x54465E, alpha), rgb(0xF2A268, alpha),
                   rgb(0xF2A268, alpha));
  // The sun just down behind the mesas: its glow only.
  for (int i = 0; i < 10; i++) DrawCircleV({1.28f * H, 0.53f * H}, (0.34f - 0.03f * float(i)) * H, rgb(0xFFD890, 0.07f * alpha));
  static const float far[][2] = {{-1, 0.55f}, {0.2f, 0.55f}, {0.24f, 0.47f}, {0.62f, 0.47f}, {0.67f, 0.55f}, {1.02f, 0.56f}, {1.05f, 0.51f}, {1.45f, 0.51f}, {1.5f, 0.56f}, {4, 0.55f}};
  layer([](float x) { return along(far, 10, x); }, 0xC8704A, 0xA85838, 0.47f, 0.7f);
  static const float near[][2] = {{-1, 0.61f}, {0.05f, 0.62f}, {0.5f, 0.6f}, {0.95f, 0.62f}, {1.0f, 0.55f}, {1.03f, 0.545f}, {1.2f, 0.545f}, {1.24f, 0.62f}, {1.6f, 0.59f}, {4, 0.6f}};
  layer([](float x) { return along(near, 10, x); }, 0x9A4E30, 0x6C3420, 0.54f, 0.8f);
  layer([](float x) { return 0.72f + 0.045f * std::sin(x * 2.3f + 0.6f) + 0.02f * std::sin(x * 5.1f); }, 0x6A3820, 0x38200F, 0.68f, 1.0f);
}

float titleCardAlpha(float t) {
  if (t <= kTitleHold) return 1;
  float f = std::clamp((t - kTitleHold) / kTitleFade, 0.0f, 1.0f);
  return 1 - f * f * (3 - 2 * f);
}

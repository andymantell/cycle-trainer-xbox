// The UI's Canvas on the CoreS3 SE's screen, through M5GFX: either an
// off-screen sprite pushed whole (no flicker) or the display itself.
//
// UNTESTED ON HARDWARE: the fonts are guesses at the sizes ui.cpp assumes
// (font_height); tune them on the board at E0/E3.
#pragma once

#include <M5Unified.h>

#include "ui.h"

namespace bridge {

class GfxCanvas : public Canvas {
 public:
  explicit GfxCanvas(lgfx::LovyanGFX& gfx) : s_(gfx) {}

  void fill(Rect r, Colour c) override { s_.fillRect(r.x, r.y, r.w, r.h, rgb(c)); }
  void round(Rect r, int radius, Colour c) override { s_.fillRoundRect(r.x, r.y, r.w, r.h, radius, rgb(c)); }
  void circle(int cx, int cy, int r, Colour c) override { s_.fillCircle(cx, cy, r, rgb(c)); }
  void triangle(int x0, int y0, int x1, int y1, int x2, int y2, Colour c) override {
    s_.fillTriangle(x0, y0, x1, y1, x2, y2, rgb(c));
  }
  void text(Rect box, Font f, Align a, Colour c, const char* str) override {
    switch (f) {
      case Font::Small: s_.setFont(&fonts::FreeSansBold9pt7b); s_.setTextSize(1); break;
      case Font::Medium: s_.setFont(&fonts::FreeSansBold12pt7b); s_.setTextSize(1); break;
      case Font::Large: s_.setFont(&fonts::FreeSansBold18pt7b); s_.setTextSize(1); break;
      case Font::Huge: s_.setFont(&fonts::FreeSansBold24pt7b); s_.setTextSize(2); break;
    }
    s_.setTextColor(rgb(c));
    int x = box.x + 2;
    textdatum_t d = middle_left;
    if (a == Align::Centre) {
      x = box.x + box.w / 2;
      d = middle_center;
    } else if (a == Align::Right) {
      x = box.x + box.w - 2;
      d = middle_right;
    }
    s_.setTextDatum(d);
    s_.drawString(str, x, box.y + box.h / 2);
  }

 private:
  uint32_t rgb(Colour c) { return s_.color888((c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF); }
  lgfx::LovyanGFX& s_;
};

}  // namespace bridge

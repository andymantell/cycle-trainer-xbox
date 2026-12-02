// A Canvas for tests: records what was drawn and notes anything off the
// screen or (by the rough width estimate) too big for its box.
#pragma once

#include <string.h>

#include <string>
#include <utility>
#include <vector>

#include "ui.h"

using namespace bridge;

// Records what was drawn and checks it.
class CheckCanvas : public Canvas {
 public:
  std::vector<std::string> problems;
  std::vector<std::string> texts;
  static bool inside(Rect r) { return r.x >= 0 && r.y >= 0 && r.x + r.w <= kScreenW && r.y + r.h <= kScreenH; }
  void fill(Rect r, Colour) override {
    if (!inside(r)) problems.push_back("fill off screen");
  }
  int hearts = 0;  // circles in the heart rate card
  void round(Rect r, int, Colour) override {
    if (!inside(r)) problems.push_back("card off screen");
  }
  void circle(int cx, int cy, int r, Colour) override {
    if (!inside(Rect{(int16_t)(cx - r), (int16_t)(cy - r), (int16_t)(2 * r), (int16_t)(2 * r)}))
      problems.push_back("circle off screen");
    if (Ui::kHr.contains(cx, cy)) hearts++;
  }
  void triangle(int x0, int y0, int x1, int y1, int x2, int y2, Colour) override {
    for (auto p : {std::pair<int, int>{x0, y0}, {x1, y1}, {x2, y2}})
      if (p.first < 0 || p.first > kScreenW || p.second < 0 || p.second > kScreenH)
        problems.push_back("triangle off screen");
  }
  void text(Rect box, Font f, Align, Colour, const char* s) override {
    texts.push_back(s);
    if (!inside(box)) problems.push_back(std::string("text box off screen: ") + s);
    int w = (int)strlen(s) * font_char_width(f);
    if (w > box.w) problems.push_back(std::string("text too wide for its box: ") + s);
    if (font_height(f) > box.h + 4) problems.push_back(std::string("text too tall for its box: ") + s);
  }
};

inline bool has_text(const CheckCanvas& c, const char* s) {
  for (auto& t : c.texts)
    if (t == s) return true;
  return false;
}


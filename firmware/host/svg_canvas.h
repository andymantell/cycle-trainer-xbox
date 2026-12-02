// A Canvas that writes SVG, to look at the screen's layout on a PC. Fonts
// are approximations of the ESP32's; check the real thing on the board.
#pragma once

#include <stdio.h>

#include <string>

#include "ui.h"

namespace bridge {

class SvgCanvas : public Canvas {
 public:
  std::string body;

  void fill(Rect r, Colour c) override {
    char buf[160];
    snprintf(buf, sizeof buf, "<rect x='%d' y='%d' width='%d' height='%d' fill='#%06X'/>\n", r.x, r.y, r.w, r.h, c);
    body += buf;
  }
  void round(Rect r, int radius, Colour c) override {
    char buf[200];
    snprintf(buf, sizeof buf, "<rect x='%d' y='%d' width='%d' height='%d' rx='%d' fill='#%06X'/>\n", r.x, r.y, r.w, r.h,
             radius, c);
    body += buf;
  }
  void circle(int cx, int cy, int r, Colour c) override {
    char buf[160];
    snprintf(buf, sizeof buf, "<circle cx='%d' cy='%d' r='%d' fill='#%06X'/>\n", cx, cy, r, c);
    body += buf;
  }
  void triangle(int x0, int y0, int x1, int y1, int x2, int y2, Colour c) override {
    char buf[200];
    snprintf(buf, sizeof buf, "<polygon points='%d,%d %d,%d %d,%d' fill='#%06X'/>\n", x0, y0, x1, y1, x2, y2, c);
    body += buf;
  }
  void text(Rect box, Font f, Align a, Colour c, const char* s) override {
    int x = a == Align::Left ? box.x + 2 : a == Align::Right ? box.x + box.w - 2 : box.x + box.w / 2;
    const char* anchor = a == Align::Left ? "start" : a == Align::Right ? "end" : "middle";
    int size = font_height(f);
    char buf[256];
    snprintf(buf, sizeof buf,
             "<text x='%d' y='%d' font-family='Helvetica, Arial, sans-serif' font-weight='bold' font-size='%d' "
             "text-anchor='%s' dominant-baseline='central' fill='#%06X'>",
             x, box.y + box.h / 2, size, anchor, c);
    body += buf;
    for (const char* p = s; *p; p++) {
      if (*p == '<') body += "&lt;";
      else if (*p == '&') body += "&amp;";
      else body += *p;
    }
    body += "</text>\n";
  }
  std::string svg() const {
    char head[200];
    snprintf(head, sizeof head,
             "<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d' viewBox='0 0 %d %d'>\n", kScreenW,
             kScreenH, kScreenW, kScreenH);
    return head + body + "</svg>\n";
  }
};

}  // namespace bridge

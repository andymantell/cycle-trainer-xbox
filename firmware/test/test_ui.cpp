// Gestures, what they do on each screen, and a layout check: everything on
// screen, and every piece of text (by a rough width estimate) inside its box.
#include <string.h>

#include <string>
#include <vector>

#include "check.h"
#include "ui.h"

using namespace bridge;

namespace {

Gesture press(GestureReader& r, std::vector<std::pair<int, int>> path, uint32_t start, uint32_t step,
              uint32_t* long_at = nullptr) {
  Gesture out;
  uint32_t t = start;
  for (auto& p : path) {
    Gesture g = r.update(true, p.first, p.second, t);
    if (g.kind != Gesture::None) {
      out = g;
      if (long_at) *long_at = t;
    }
    t += step;
  }
  Gesture g = r.update(false, 0, 0, t);  // up: the chip may not say where
  return g.kind != Gesture::None ? g : out;
}

TEST(gestures) {
  GestureReader r;
  Gesture g = press(r, {{100, 50}, {104, 52}, {103, 49}}, 1000, 30);
  CHECK_EQ(g.kind, Gesture::Tap);
  CHECK_EQ(g.x, 100);
  CHECK_EQ(g.y, 50);

  g = press(r, {{150, 200}, {150, 170}, {152, 140}}, 2000, 30);
  CHECK_EQ(g.kind, Gesture::SwipeUp);
  g = press(r, {{150, 60}, {148, 90}, {150, 120}}, 3000, 30);
  CHECK_EQ(g.kind, Gesture::SwipeDown);
  g = press(r, {{50, 100}, {100, 110}, {150, 120}}, 4000, 30);  // sideways: nothing
  CHECK_EQ(g.kind, Gesture::None);
  g = press(r, {{50, 100}, {50, 125}}, 5000, 30);  // moved, but not far enough to swipe
  CHECK_EQ(g.kind, Gesture::None);

  std::vector<std::pair<int, int>> still(30, {160, 120});
  uint32_t long_at = 0;
  g = press(r, still, 6000, 50, &long_at);  // 1.5 s
  CHECK_EQ(g.kind, Gesture::LongPress);
  CHECK(long_at - 6000 >= GestureReader::kLongMs && long_at - 6000 < GestureReader::kLongMs + 50);
}

View ride_view() {
  View v;
  v.wifi = true;
  v.ip = "192.168.100.200";
  v.ssid = "A network with a long name indeed";
  v.trainer.state = TL_READY;
  strcpy(v.trainer.name, "Zwift Hub 1234");
  v.game = true;
  v.game_name = "A game with a long name, too long";
  v.has_display = true;
  v.display = tl_display{TL_SCREEN_RIDING, 12, 24, TL_MODE_HILLS, 0, -125, 36000, 99999};
  v.has_power = v.has_cadence = v.has_hr = true;
  v.power = 1888;
  v.cadence = 123;
  v.hr = 199;
  return v;
}

Gesture tap(int x, int y) {
  Gesture g;
  g.kind = Gesture::Tap;
  g.x = (int16_t)x;
  g.y = (int16_t)y;
  return g;
}

Gesture of(Gesture::Kind k) {
  Gesture g;
  g.kind = k;
  return g;
}

TEST(ride_actions) {
  Ui ui;
  View v = ride_view();
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  CHECK(ui.handle(tap(160, 30), v, 1) == Action::ShiftUp);
  CHECK(ui.handle(tap(300, 119), v, 1) == Action::ShiftUp);
  CHECK(ui.handle(tap(160, 120), v, 1) == Action::ShiftDown);
  CHECK(ui.handle(tap(10, 230), v, 1) == Action::ShiftDown);
  CHECK(ui.handle(of(Gesture::SwipeUp), v, 1) == Action::ShiftUp);
  CHECK(ui.handle(of(Gesture::SwipeDown), v, 1) == Action::ShiftDown);
  CHECK(ui.handle(tap(Ui::kPause.x + 5, Ui::kPause.y + 5), v, 1) == Action::Pause);

  v.game = false;  // nobody listening: taps do nothing
  CHECK(ui.handle(tap(160, 30), v, 1) == Action::None);
  CHECK(ui.handle(tap(Ui::kPause.x + 5, Ui::kPause.y + 5), v, 1) == Action::None);

  v = ride_view();
  v.trainer.state = TL_SCANNING;  // Status screen: no shifting
  CHECK(ui.screen(v) == Ui::Screen::Status);
  CHECK(ui.handle(tap(160, 30), v, 1) == Action::None);
}

TEST(settings_actions) {
  Ui ui;
  View v = ride_view();
  CHECK(ui.handle(of(Gesture::LongPress), v, 1000) == Action::None);
  CHECK(ui.screen(v) == Ui::Screen::Settings);
  auto row = [](int i) { Rect r = Ui::settings_row(i); return tap(r.x + r.w / 2, r.y + r.h / 2); };
  CHECK(ui.handle(row(Ui::kRowRelease), v, 1100) == Action::ReleaseTrainer);
  v.trainer.state = TL_RELEASED;
  CHECK(ui.handle(row(Ui::kRowRelease), v, 1200) == Action::TakeTrainer);
  CHECK(ui.handle(row(Ui::kRowBrightness), v, 1300) == Action::Brightness);
  CHECK(ui.handle(row(Ui::kRowForget), v, 1400) == Action::None);  // asks first
  CHECK(ui.handle(row(Ui::kRowForget), v, 1500) == Action::ForgetTrainer);
  CHECK(ui.handle(row(Ui::kRowForget), v, 1600) == Action::None);
  CHECK(ui.handle(row(Ui::kRowBrightness), v, 1700) == Action::Brightness);
  CHECK(ui.handle(row(Ui::kRowForget), v, 1800) == Action::None);  // something between: asks again
  CHECK(ui.handle(of(Gesture::SwipeUp), v, 1900) == Action::None);  // no shifting in settings
  CHECK(ui.handle(row(Ui::kRowBack), v, 2000) == Action::None);
  CHECK(ui.screen(v) != Ui::Screen::Settings);

  // Settings closes itself when left alone.
  ui.handle(of(Gesture::LongPress), v, 5000);
  CHECK(ui.screen(v) == Ui::Screen::Settings);
  ui.handle(Gesture{}, v, 5000 + Ui::kSettingsIdleMs + 1);
  CHECK(ui.screen(v) != Ui::Screen::Settings);
}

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

bool has_text(const CheckCanvas& c, const char* s) {
  for (auto& t : c.texts)
    if (t == s) return true;
  return false;
}

TEST(layout_fits) {
  std::vector<View> views;
  View v = ride_view();
  views.push_back(v);
  v.display.mode = TL_MODE_ERG;
  v.display.target_watts = 1500;
  views.push_back(v);
  v.display.screen = TL_SCREEN_PAUSED;
  views.push_back(v);
  v.has_power = v.has_cadence = v.has_hr = false;
  v.game = false;
  views.push_back(v);
  v.power = -999;
  v.has_power = true;
  views.push_back(v);
  for (uint8_t s = TL_SCANNING; s <= TL_RELEASED; s++) {
    View w = ride_view();
    w.trainer.state = s;
    w.wifi = s % 2;
    views.push_back(w);
  }
  for (size_t i = 0; i < views.size(); i++) {
    for (int settings = 0; settings < 2; settings++) {
      Ui ui;
      if (settings) ui.handle(of(Gesture::LongPress), views[i], 1);
      CheckCanvas c;
      ui.draw(c, views[i], 2);
      for (auto& p : c.problems) printf("      view %zu%s: %s\n", i, settings ? " settings" : "", p.c_str());
      CHECK(c.problems.empty());
    }
  }
}

TEST(ride_layout_regions) {
  const Rect regions[] = {Ui::kPause, Ui::kTopBar, Ui::kWatts, Ui::kGear, Ui::kCadence, Ui::kHr, Ui::kExtra};
  const size_t n = sizeof regions / sizeof regions[0];
  for (size_t i = 0; i < n; i++) {
    CHECK(CheckCanvas::inside(regions[i]));
    for (size_t j = i + 1; j < n; j++) {
      const Rect &a = regions[i], &b = regions[j];
      bool overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
      CHECK(!overlap);
    }
  }
  // The Pause button is big enough to hit on the move (Apple suggests 44 pt; this is pixels on a 2" screen).
  CHECK(Ui::kPause.w >= 80 && Ui::kPause.h >= 40);
  for (int i = 0; i + 1 < Ui::kSettingsRows; i++)
    CHECK(Ui::settings_row(i).y + Ui::settings_row(i).h <= Ui::settings_row(i + 1).y);
}

TEST(gear_is_only_what_the_game_says) {
  Ui ui;
  View v = ride_view();
  v.display.gear = 5;
  v.display.gear_count = 11;
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(has_text(c, "5"));
  CHECK(has_text(c, "of 11"));
  // A shift tap changes nothing on screen but the flash until DISPLAY says so.
  ui.handle(tap(160, 30), v, 1);
  CheckCanvas d;
  ui.draw(d, v, 2);
  CHECK(has_text(d, "5"));
  v.display.gear = 6;
  CheckCanvas e;
  ui.draw(e, v, 3);
  CHECK(has_text(e, "6"));
  v.has_display = false;
  CheckCanvas f;
  ui.draw(f, v, 4);
  CHECK(!has_text(f, "6") && !has_text(f, "of 11"));
}

TEST(heart_beside_heart_rate) {
  Ui ui;
  View v = ride_view();
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK_EQ(c.hearts, 2);  // the heart's two lobes
  CHECK(has_text(c, "199"));
}

TEST(pause_label) {
  Ui ui;
  View v = ride_view();
  CheckCanvas a;
  ui.draw(a, v, 1);
  CHECK(has_text(a, "Pause"));
  v.display.screen = TL_SCREEN_PAUSED;
  CheckCanvas b;
  ui.draw(b, v, 1);
  CHECK(has_text(b, "Resume"));
}

}  // namespace

int main() {
  RUN(gestures);
  RUN(ride_actions);
  RUN(settings_actions);
  RUN(layout_fits);
  RUN(ride_layout_regions);
  RUN(gear_is_only_what_the_game_says);
  RUN(heart_beside_heart_rate);
  RUN(pause_label);
  return report();
}

// Gestures, what they do on each screen, and a layout check: everything on
// screen, and every piece of text (by a rough width estimate) inside its box.
#include <string.h>

#include <string>
#include <vector>

#include "check.h"
#include "check_canvas.h"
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
  g = press(r, {{50, 100}, {100, 110}, {150, 120}}, 4000, 30);  // sideways
  CHECK_EQ(g.kind, Gesture::SwipeRight);
  g = press(r, {{250, 100}, {200, 95}, {150, 90}}, 4500, 30);
  CHECK_EQ(g.kind, Gesture::SwipeLeft);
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

tl_choice fork_choice() {
  tl_choice c{};
  c.id = 7;
  c.flags = TL_CHOICE_OPEN;
  c.current = TL_SIDE_RIGHT;
  strcpy(c.title, "Oygarden ahead");
  strcpy(c.left, "Up the quarry road");
  strcpy(c.right, "By the river");
  return c;
}

TEST(choice_actions) {
  Ui ui;
  View v = ride_view();
  const uint32_t t0 = 10000;
  CheckCanvas c;
  ui.draw(c, v, t0);
  tl_choice ch = fork_choice();
  v.has_choice = true;
  v.choice = &ch;
  CHECK(ui.screen(v) == Ui::Screen::Choice);
  ui.draw(c, v, t0);
  // A tap on its way to the ride screen as the arrows came up picks nothing.
  CHECK(ui.handle(tap(80, 100), v, t0 + 200) == Action::None);
  const uint32_t t1 = t0 + Ui::kChoiceGraceMs;
  CHECK(ui.handle(tap(4, 48), v, t1) == Action::PickLeft);
  CHECK(ui.handle(tap(159, 239), v, t1) == Action::PickLeft);  // the whole half, numbers and all
  CHECK(ui.handle(tap(160, 48), v, t1) == Action::PickRight);
  CHECK(ui.handle(tap(316, 200), v, t1) == Action::PickRight);
  CHECK(ui.handle(of(Gesture::SwipeLeft), v, t1) == Action::PickLeft);
  CHECK(ui.handle(of(Gesture::SwipeRight), v, t1) == Action::PickRight);
  CHECK(ui.handle(of(Gesture::SwipeUp), v, t1) == Action::ShiftUp);
  CHECK(ui.handle(of(Gesture::SwipeDown), v, t1) == Action::ShiftDown);
  CHECK(ui.handle(tap(Ui::kPause.x + 5, Ui::kPause.y + 5), v, t1) == Action::Pause);
  CHECK(ui.handle(tap(250, 20), v, t1) == Action::None);  // the title

  // Another choice straight after this one: the same moment's grace.
  ch.id = 8;
  CHECK(ui.handle(tap(80, 100), v, t1 + 100) == Action::None);
  CHECK(ui.handle(tap(80, 100), v, t1 + 100 + Ui::kChoiceGraceMs) == Action::PickLeft);

  // Gone: a late tap doesn't change gear, but Pause works at once.
  v.has_choice = false;
  const uint32_t t2 = t1 + 5000;
  ui.draw(c, v, t2);
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  CHECK(ui.handle(tap(80, 100), v, t2 + 100) == Action::None);
  CHECK(ui.handle(tap(Ui::kPause.x + 5, Ui::kPause.y + 5), v, t2 + 100) == Action::Pause);
  CHECK(ui.handle(tap(80, 100), v, t2 + Ui::kChoiceGraceMs) == Action::ShiftUp);

  // Only while riding, and with the trainer asleep too.
  v.has_choice = true;
  v.trainer.state = TL_SCANNING;
  CHECK(ui.screen(v) == Ui::Screen::Choice);
  v.display.screen = TL_SCREEN_PAUSED;
  CHECK(ui.screen(v) != Ui::Screen::Choice);
}

TEST(choice_fits) {
  View v = ride_view();
  tl_choice ch = fork_choice();
  v.has_choice = true;
  v.choice = &ch;
  Ui ui;
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(c.problems.empty());
  CHECK(has_text(c, "Oygarden ahead") && has_text(c, "quarry road") && has_text(c, "Gear 12") && has_text(c, "1888 W"));
  // The longest the protocol carries, with and without a space, and none.
  const char* longest[] = {"Thirty-two characters, all of it", "Thirtytwocharacterswithoutaspace", ""};
  for (const char* s : longest) {
    strcpy(ch.title, s);
    strcpy(ch.left, s);
    strcpy(ch.right, s);
    CheckCanvas d;
    ui.draw(d, v, 2);
    for (auto& p : d.problems) printf("      '%s': %s\n", s, p.c_str());
    CHECK(d.problems.empty());
  }
}

// The start-up splash: Trailhead's emblem and name, on screen, until its
// time is up or a touch skips it (a touch that does nothing else).
TEST(splash) {
  Ui ui;
  View v = ride_view();
  ui.show_splash(1000);
  CheckCanvas c;
  ui.draw(c, v, 10);
  CHECK(has_text(c, "Trailhead"));
  CHECK(!has_text(c, "Pause"));
  CHECK(c.problems.empty());
  CHECK(ui.handle(tap(Ui::kPause.x + 4, Ui::kPause.y + 4), v, 20) == Action::None);
  CheckCanvas d;
  ui.draw(d, v, 30);
  CHECK(has_text(d, "Pause"));
  Ui later;
  later.show_splash(1000);
  CheckCanvas e;
  later.draw(e, v, 1000);
  CHECK(has_text(e, "Pause"));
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
  RUN(choice_actions);
  RUN(choice_fits);
  RUN(splash);
  return report();
}

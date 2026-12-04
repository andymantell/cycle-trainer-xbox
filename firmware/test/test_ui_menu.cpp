// The game's menus on the handlebar screen: what each layout draws and
// what a touch on it reports.
#include <stdio.h>
#include <string.h>

#include "check.h"
#include "check_canvas.h"
#include "ui.h"

namespace {

tl_menu menu(uint8_t layout, const char* title, const char* action, int items, uint8_t selected = TL_MENU_NO_SELECTION,
             uint8_t flags = TL_MENU_HAS_BACK) {
  tl_menu m{};
  m.id = 7;
  m.layout = layout;
  m.selected = selected;
  m.flags = flags;
  m.count = (uint8_t)items;
  snprintf(m.title, sizeof m.title, "%s", title);
  snprintf(m.action, sizeof m.action, "%s", action);
  for (int i = 0; i < items; i++) {
    snprintf(m.items[i].label, sizeof m.items[i].label, "Item %d", i);
    snprintf(m.items[i].detail, sizeof m.items[i].detail, "detail %d", i);
  }
  return m;
}

View view(const tl_menu& m) {
  View v;
  v.wifi = true;
  v.trainer.state = TL_READY;
  v.game = true;
  v.has_display = true;
  v.display.screen = TL_SCREEN_MENU;
  v.has_menu = true;
  v.menu = &m;
  return v;
}

Gesture tap(Rect r) {
  Gesture g;
  g.kind = Gesture::Tap;
  g.x = (int16_t)(r.x + r.w / 2);
  g.y = (int16_t)(r.y + r.h / 2);
  return g;
}
Gesture of(Gesture::Kind k) {
  Gesture g;
  g.kind = k;
  g.x = 160;
  g.y = 120;
  return g;
}

TEST(when_the_menu_shows) {
  tl_menu m = menu(TL_MENU_LIST, "Workouts", "", 5);
  Ui ui;
  View v = view(m);
  CHECK(ui.screen(v) == Ui::Screen::Menu);
  v.trainer.state = TL_SCANNING;  // the trainer asleep: still the menu
  CHECK(ui.screen(v) == Ui::Screen::Menu);
  v.display.screen = TL_SCREEN_PAUSED;
  CHECK(ui.screen(v) == Ui::Screen::Menu);
  v.display.screen = TL_SCREEN_RIDING;
  CHECK(ui.screen(v) == Ui::Screen::Status);
  v.trainer.state = TL_READY;
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  v = view(m);
  v.has_menu = false;
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  v = view(m);
  v.game = false;
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  v = view(m);  // a long press still opens Settings
  Gesture g = of(Gesture::LongPress);
  ui.handle(g, v, 1);
  CHECK(ui.screen(v) == Ui::Screen::Settings);
}

TEST(back_and_button) {
  tl_menu m = menu(TL_MENU_SUMMARY, "Ready", "Start ride", 3);
  Ui ui;
  View v = view(m);
  CHECK(ui.handle(tap(Ui::kMenuBack), v, 1) == Action::MenuBack);
  CHECK(ui.handle(tap(Ui::kMenuButton), v, 1) == Action::MenuAction);
  CHECK(ui.handle(tap(Ui::summary_row(0)), v, 1) == Action::None);  // rows aren't buttons
  m.flags = 0;
  m.action[0] = 0;
  CHECK(ui.handle(tap(Ui::kMenuBack), v, 1) == Action::None);
  CHECK(ui.handle(tap(Ui::kMenuButton), v, 1) == Action::None);
}

TEST(list_choose_and_scroll) {
  tl_menu m = menu(TL_MENU_LIST, "Workouts", "", 13, 0);
  Ui ui;
  View v = view(m);
  CHECK(ui.handle(tap(Ui::list_row(m, 1)), v, 1) == Action::MenuChoose);
  CHECK_EQ(ui.action_value(), 1);
  CHECK(ui.handle(of(Gesture::SwipeUp), v, 1) == Action::None);  // scrolling is the bridge's own
  CHECK_EQ(ui.list_scroll(), 3);
  CHECK(ui.handle(tap(Ui::list_row(m, 2)), v, 1) == Action::MenuChoose);
  CHECK_EQ(ui.action_value(), 5);
  for (int i = 0; i < 6; i++) ui.handle(of(Gesture::SwipeUp), v, 1);
  CHECK_EQ(ui.list_scroll(), 10);  // stops with the last row at the bottom
  CHECK(ui.handle(tap(Ui::list_row(m, 2)), v, 1) == Action::MenuChoose);
  CHECK_EQ(ui.action_value(), 12);
  for (int i = 0; i < 6; i++) ui.handle(of(Gesture::SwipeDown), v, 1);
  CHECK_EQ(ui.list_scroll(), 0);

  // A short list: a tap below the last row does nothing.
  tl_menu s = menu(TL_MENU_LIST, "Short", "", 2);
  s.id = 8;
  v = view(s);
  CHECK(ui.handle(tap(Ui::list_row(s, 2)), v, 1) == Action::None);
  CHECK(ui.handle(of(Gesture::SwipeUp), v, 1) == Action::None);
  CHECK_EQ(ui.list_scroll(), 0);
}

TEST(list_follows_the_games_selection) {
  tl_menu m = menu(TL_MENU_LIST, "Workouts", "", 13, 8);
  Ui ui;
  View v = view(m);
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK_EQ(ui.list_scroll(), 6);  // the selected row is on screen from the start
  CHECK(has_text(c, "Item 8"));
  ui.handle(of(Gesture::SwipeDown), v, 2);
  CHECK_EQ(ui.list_scroll(), 3);
  m.selected = 9;  // same menu, the gamepad moved the cursor: follow it
  CheckCanvas d;
  ui.draw(d, v, 3);
  CHECK(has_text(d, "Item 9"));
  m.id = 9;  // a different menu starts at its own selection
  m.selected = 0;
  CheckCanvas e;
  ui.draw(e, v, 4);
  CHECK_EQ(ui.list_scroll(), 0);
}

TEST(list_with_a_button_is_one_line_rows) {
  tl_menu m = menu(TL_MENU_LIST, "Rolling", "Start", 5, 0);
  Ui ui;
  View v = view(m);
  for (int k = 0; k < Ui::kListRows; k++) {
    Rect r = Ui::list_row(m, k);
    CHECK(r.h >= 40);                              // still big enough to hit
    CHECK(r.y + r.h <= Ui::kMenuButton.y);         // and clear of the button
  }
  CHECK(ui.handle(tap(Ui::list_row(m, 2)), v, 1) == Action::MenuChoose);
  CHECK_EQ(ui.action_value(), 2);
  CHECK(ui.handle(tap(Ui::kMenuButton), v, 1) == Action::MenuAction);
}

TEST(cards) {
  tl_menu m = menu(TL_MENU_CARDS, "Courses", "", 4, 1);
  Ui ui;
  View v = view(m);
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(has_text(c, "Item 1"));  // starts on the game's selection
  CHECK(has_text(c, "Select"));  // the button is always there
  CHECK(ui.handle(of(Gesture::SwipeRight), v, 1) == Action::MenuFocus);  // right moves the TV's highlight right
  CHECK_EQ(ui.action_value(), 2);
  CHECK(ui.handle(tap(Ui::kCardNext), v, 1) == Action::MenuFocus);
  CHECK_EQ(ui.action_value(), 3);
  CHECK(ui.handle(tap(Ui::kCardNext), v, 1) == Action::None);  // the last card
  CHECK(ui.handle(tap(Ui::kMenuButton), v, 1) == Action::MenuChoose);
  CHECK_EQ(ui.action_value(), 3);
  CHECK(ui.handle(of(Gesture::SwipeLeft), v, 1) == Action::MenuFocus);
  CHECK(ui.handle(tap(Ui::kCardPrev), v, 1) == Action::MenuFocus);
  CHECK_EQ(ui.action_value(), 1);
  CHECK(ui.handle(tap(Ui::kCardBody), v, 1) == Action::MenuChoose);  // tapping the card chooses it too
  CHECK_EQ(ui.action_value(), 1);
  snprintf(m.action, sizeof m.action, "Ride this");
  CheckCanvas d;
  ui.draw(d, v, 2);
  CHECK(has_text(d, "Ride this"));

  tl_menu none = menu(TL_MENU_CARDS, "Empty", "", 0);
  none.id = 9;
  v = view(none);
  CHECK(ui.handle(tap(Ui::kMenuButton), v, 1) == Action::None);
}

TEST(value) {
  tl_menu m = menu(TL_MENU_VALUE, "How long?", "Done", 1);
  snprintf(m.items[0].label, sizeof m.items[0].label, "45");
  snprintf(m.items[0].detail, sizeof m.items[0].detail, "minutes");
  Ui ui;
  View v = view(m);
  CHECK(ui.handle(tap(Ui::kValueLess), v, 1) == Action::MenuLess);
  CHECK(ui.handle(tap(Ui::kValueMore), v, 1) == Action::MenuMore);
  CHECK(ui.handle(tap(Ui::kMenuButton), v, 1) == Action::MenuAction);
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(has_text(c, "45") && has_text(c, "minutes") && has_text(c, "Done"));
  // The value shown is only ever the game's.
  snprintf(m.items[0].label, sizeof m.items[0].label, "Mountain bike");
  CheckCanvas d;
  ui.draw(d, v, 2);
  CHECK(has_text(d, "Mountain bike") && !has_text(d, "45"));
}

TEST(grid) {
  tl_menu m = menu(TL_MENU_GRID, "Home", "", 4, 0, 0);
  Ui ui;
  View v = view(m);
  for (int i = 0; i < 4; i++) {
    CHECK(ui.handle(tap(Ui::grid_tile(m, i)), v, 1) == Action::MenuChoose);
    CHECK_EQ(ui.action_value(), i);
  }
  m.count = 2;
  CHECK(ui.handle(tap(Ui::grid_tile(m, 3)), v, 1) == Action::None);
}

TEST(none_and_unknown_layouts) {
  tl_menu m = menu(TL_MENU_NONE, "", "", 0);
  Ui ui;
  View v = view(m);
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(has_text(c, "Menu is on the TV"));
  // With a title, none is a note: the title, and nothing about the TV.
  snprintf(m.title, sizeof m.title, "%s", "Loading...");
  CheckCanvas n;
  ui.draw(n, v, 1);
  CHECK(has_text(n, "Loading..."));
  CHECK(!has_text(n, "Menu is on the TV"));
  CHECK(ui.handle(tap(Ui::kMenuBack), v, 1) == Action::MenuBack);
  CHECK(ui.handle(of(Gesture::Tap), v, 1) == Action::None);
  m.layout = 77;  // from a later version
  CheckCanvas d;
  ui.draw(d, v, 1);
  CHECK(has_text(d, "Menu is on the TV"));
}

// Every layout, with the longest strings the protocol allows and the most
// items, with and without the button: nothing off the screen, no text
// wider than its box.
TEST(everything_fits) {
  const char* longest = "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW";  // 32 wide characters
  for (uint8_t layout = TL_MENU_NONE; layout <= TL_MENU_GRID + 1; layout++) {
    for (int button = 0; button < 2; button++) {
      for (int wide = 0; wide < 2; wide++) {
        for (int items : {0, 1, 4, TL_MAX_MENU_ITEMS}) {
          tl_menu m = menu(layout, wide ? longest : "Title", button ? (wide ? longest : "Go") : "", items, 0);
          if (wide)
            for (int i = 0; i < items; i++) {
              strcpy(m.items[i].label, longest);
              strcpy(m.items[i].detail, longest);
            }
          Ui ui;
          View v = view(m);
          CheckCanvas c;
          ui.draw(c, v, 1);
          ui.handle(of(Gesture::SwipeUp), v, 2);  // scrolled to the end, too
          ui.handle(of(Gesture::SwipeUp), v, 2);
          ui.handle(of(Gesture::SwipeRight), v, 2);
          ui.draw(c, v, 3);
          for (auto& p : c.problems)
            printf("      layout %d button %d wide %d items %d: %s\n", layout, button, wide, items, p.c_str());
          CHECK(c.problems.empty());
        }
      }
    }
  }
}

TEST(touch_targets_do_not_overlap) {
  tl_menu with = menu(TL_MENU_LIST, "t", "Go", 3), without = menu(TL_MENU_LIST, "t", "", 3);
  auto overlap = [](Rect a, Rect b) { return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h; };
  for (int k = 0; k < Ui::kListRows; k++) {
    CHECK(!overlap(Ui::list_row(with, k), Ui::kMenuButton));
    CHECK(!overlap(Ui::list_row(with, k), Ui::kMenuBack));
    CHECK(!overlap(Ui::list_row(without, k), Ui::kMenuBack));
    CHECK(CheckCanvas::inside(Ui::list_row(without, k)));
  }
  for (int i = 0; i < 4; i++) {
    CHECK(!overlap(Ui::grid_tile(with, i), Ui::kMenuButton));
    CHECK(CheckCanvas::inside(Ui::grid_tile(without, i)));
    for (int j = i + 1; j < 4; j++) CHECK(!overlap(Ui::grid_tile(without, i), Ui::grid_tile(without, j)));
  }
  for (Rect r : {Ui::kCardPrev, Ui::kCardBody, Ui::kCardNext, Ui::kValueLess, Ui::kValueMore}) {
    CHECK(!overlap(r, Ui::kMenuButton));
    CHECK(!overlap(r, Ui::kMenuBack));
  }
  CHECK(!overlap(Ui::kCardPrev, Ui::kCardBody) && !overlap(Ui::kCardBody, Ui::kCardNext));
}

}  // namespace

int main() {
  RUN(when_the_menu_shows);
  RUN(back_and_button);
  RUN(list_choose_and_scroll);
  RUN(list_follows_the_games_selection);
  RUN(list_with_a_button_is_one_line_rows);
  RUN(cards);
  RUN(value);
  RUN(grid);
  RUN(none_and_unknown_layouts);
  RUN(everything_fits);
  RUN(touch_targets_do_not_overlap);
  return report();
}

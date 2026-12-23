// Draws each screen in a few states as SVG files, to see the layout
// without the board:  ./ui_preview out/   (CI keeps them as an artifact)
#include <stdio.h>
#include <string.h>

#include <string>

#include "svg_canvas.h"
#include "ui.h"

using namespace bridge;

namespace {

View riding() {
  View v;
  v.wifi = true;
  v.ssid = "HomeNet";
  v.ip = "192.168.1.50";
  v.trainer.state = TL_READY;
  v.trainer.rssi = -58;
  strcpy(v.trainer.name, "Zwift Hub");
  v.game = true;
  v.game_name = "Xbox";
  v.has_display = true;
  v.display = tl_display{TL_SCREEN_RIDING, 7, 12, TL_MODE_HILLS, 0, 42, 1534, 12400};
  v.has_power = v.has_cadence = v.has_hr = true;
  v.power = 238;
  v.cadence = 88;
  v.hr = 152;
  return v;
}

void write(const std::string& dir, const char* name, Ui& ui, const View& v, uint32_t now) {
  SvgCanvas c;
  ui.draw(c, v, now);
  std::string path = dir + "/" + name + ".svg";
  FILE* f = fopen(path.c_str(), "w");
  if (!f) {
    perror(path.c_str());
    return;
  }
  fputs(c.svg().c_str(), f);
  fclose(f);
  printf("%s\n", path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  uint32_t now = 100000;

  {
    Ui ui;
    View v;
    v.trainer.state = TL_SCANNING;
    write(dir, "status_starting", ui, v, now);
    {
      Ui splash;
      splash.show_splash(now + 1000);
      write(dir, "splash", splash, v, now);
    }
    v = riding();
    v.trainer = tl_bridge_state{};
    v.trainer.state = TL_SCANNING;
    v.game = false;
    write(dir, "status_scanning", ui, v, now);
    v.launch = LaunchShow::Ready;
    write(dir, "launch", ui, v, now);
    v.launch = LaunchShow::Started;
    write(dir, "loading", ui, v, now);
    v.launch = LaunchShow::Failed;
    v.launch_error = "No Xbox found";
    write(dir, "launch_failed", ui, v, now);
  }
  {
    Ui ui;
    write(dir, "ride_hills", ui, riding(), now);
    View v = riding();
    v.display.mode = TL_MODE_ERG;
    v.display.target_watts = 220;
    v.display.elapsed_s = 3725;
    write(dir, "ride_erg", ui, v, now);
    v = riding();
    v.display.screen = TL_SCREEN_PAUSED;
    write(dir, "ride_paused", ui, v, now);
    v = riding();
    v.game = false;
    v.has_display = false;
    write(dir, "ride_no_game", ui, v, now);
    v = riding();
    v.has_power = v.has_cadence = v.has_hr = false;
    v.display.gear_count = v.display.gear = 0;
    write(dir, "ride_no_numbers", ui, v, now);
    Gesture g;
    g.kind = Gesture::Tap;
    g.x = 100;
    g.y = 60;
    ui.handle(g, riding(), now);
    write(dir, "ride_shift_up", ui, riding(), now + 10);
  }
  {
    Ui ui;
    Gesture g;
    g.kind = Gesture::LongPress;
    ui.handle(g, riding(), now);
    write(dir, "settings", ui, riding(), now);
    View v = riding();  // the Xbox set up: the power page comes first
    v.launch = LaunchShow::Ready;
    Ui power;
    power.handle(g, v, now);
    write(dir, "settings_power", power, v, now);
    Gesture t;
    t.kind = Gesture::Tap;
    t.x = Ui::kPowerOff.x + 20;
    t.y = Ui::kPowerOff.y + 20;
    power.handle(t, v, now);
    write(dir, "settings_power_armed", power, v, now);
  }
  {  // which way to go
    static tl_choice fork{7, TL_CHOICE_OPEN, TL_SIDE_RIGHT, "Oygarden ahead", "Up the quarry road", "By the river"};
    static tl_choice line{8, TL_CHOICE_OPEN, TL_SIDE_LEFT, "Log pile ahead", "Main line", "Easier way"};
    View v = riding();
    v.has_choice = true;
    v.choice = &fork;
    Ui ui;
    write(dir, "choice_fork", ui, v, now);
    Gesture g;
    g.kind = Gesture::Tap;
    g.x = 60;
    g.y = 140;
    ui.handle(g, v, now + 2000);
    write(dir, "choice_tapped", ui, v, now + 2050);
    v.choice = &line;
    Ui other;
    write(dir, "choice_line", other, v, now);
  }
  {  // the game's menus
    struct Scene {
      const char* name;
      tl_menu m;
    };
    static Scene scenes[7];
    auto item = [](tl_menu& m, const char* label, const char* detail) {
      snprintf(m.items[m.count].label, sizeof m.items[0].label, "%s", label);
      snprintf(m.items[m.count].detail, sizeof m.items[0].detail, "%s", detail);
      m.count++;
    };
    auto start = [](Scene& s, const char* name, uint8_t layout, const char* title, const char* action, uint8_t sel) {
      s.name = name;
      s.m = tl_menu{};
      s.m.id = 1;
      s.m.layout = layout;
      s.m.flags = TL_MENU_HAS_BACK;
      s.m.selected = sel;
      snprintf(s.m.title, sizeof s.m.title, "%s", title);
      snprintf(s.m.action, sizeof s.m.action, "%s", action);
    };
    start(scenes[0], "menu_list", TL_MENU_LIST, "Choose a workout", "", 1);
    for (const char* w : {"Climb", "Rolling", "Intervals", "Random", "Sweet spot", "Pyramid", "Over-unders"})
      item(scenes[0].m, w, "45 min");
    start(scenes[1], "menu_cards", TL_MENU_CARDS, "Choose a course", "", 1);
    for (const char* w : {"Drovers Road", "Col des Marmottes", "Ravnefjord", "Lavender Lane", "Kitsune Trail"})
      item(scenes[1].m, w, "12.4 km, 840 m climb");
    start(scenes[2], "menu_value", TL_MENU_VALUE, "How long?", "Done", TL_MENU_NO_SELECTION);
    item(scenes[2].m, "45", "minutes");
    start(scenes[3], "menu_summary", TL_MENU_SUMMARY, "Ready to ride", "Start ride", TL_MENU_NO_SELECTION);
    item(scenes[3].m, "Workout", "Rolling");
    item(scenes[3].m, "Course", "Col des Marmottes");
    item(scenes[3].m, "Length", "45 min");
    start(scenes[4], "menu_grid", TL_MENU_GRID, "Trailhead", "", 0);
    scenes[4].m.flags = 0;
    item(scenes[4].m, "Quick ride", "Rolling, 45 min");
    item(scenes[4].m, "Workouts", "13 to choose");
    item(scenes[4].m, "Courses", "10 to choose");
    item(scenes[4].m, "Settings", "Rider, sound");
    start(scenes[5], "menu_settings_list", TL_MENU_LIST, "Rolling", "Start", 0);
    item(scenes[5].m, "Length", "45 min");
    item(scenes[5].m, "Bike", "Road");
    item(scenes[5].m, "Trainer", "Hills");
    start(scenes[6], "menu_scenery", TL_MENU_CARDS, "Where to ride?", "Ride here", 2);
    item(scenes[6].m, "Mixed", "Somewhere new every stage");
    item(scenes[6].m, "Alpine", "Pines, chalets and cows");
    item(scenes[6].m, "Cherry blossom valley", "Blossom and cedars");  // the longest name
    item(scenes[6].m, "Neon city at night", "City lights at night");
    for (Scene& s : scenes) {
      Ui ui;
      View v = riding();
      v.display.screen = TL_SCREEN_MENU;
      v.has_menu = true;
      v.menu = &s.m;
      write(dir, s.name, ui, v, now);
    }
  }
  return 0;
}

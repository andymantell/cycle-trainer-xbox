// Who's riding: a rider added with their name spelled out, changed, picked
// and removed, and the sound volumes stepped; from the gamepad and from the
// handlebars. And a rider's rides so far. Leaves pictures (riders_*.png).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <string>

#include "draw2d.h"
#include "history.h"
#include "paths.h"
#include "raster2d.h"
#include "riders.h"
#include "ride_log.h"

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
  const std::string dir = std::string(TEST_TMP) + "/riders_test_save", tmp = TEST_TMP;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  setSaveRoot(dir);
  Hud hud;
  hud.load();
  Profiles ps;
  ps.list.push_back(Profile{});
  ps.list[0].name = "Alex";
  ps.save();
  RidersScreen rs(ps, hud);
  const long now = long(std::time(nullptr));
  rs.open(sfx::Mix{}, now);

  Input in;
  double t = 0;
  auto frame = [&](std::initializer_list<Action> held, std::vector<MenuEvent> touches = {}) {
    Input::Held h{};
    for (Action a : held) h[size_t(a)] = true;
    in.update(h, t += 0.03);
    ui2d::begin(1920, 1080, 0.03f);
    const RidersScreen::Go go = rs.frame(in, touches);
    in.update(Input::Held{}, t += 0.001);
    return go;
  };
  auto press = [&](Action a, int n = 1) {
    RidersScreen::Go go = RidersScreen::Go::Stay;
    for (int i = 0; i < n; i++) go = frame({a});
    return go;
  };
  auto touch = [&](MenuEvent::Kind k, int v = 0) { return frame({}, {{k, v, 0}}); };

  frame({});
  CHECK(rs.handlebar().items.size() == 5 && rs.handlebar().items[0].label == "Alex", "a rider and four more rows");

  // Add one: their name first, spelled on the TV.
  press(Action::Down);
  press(Action::Accept);
  CHECK(rs.handlebar().title == "New rider", "%s", rs.handlebar().title.c_str());
  press(Action::Accept);
  CHECK(rs.handlebar().layout == GameMenu::None && !rs.handlebar().title.empty(), "the bridge says to spell it on the TV");
  auto letter = [&](int at, int& from) {  // walk the grid, seven across
    while (from / 7 < at / 7) press(Action::Down), from = std::min(30, from + 7);
    while (from / 7 > at / 7) press(Action::Up), from -= 7;
    while (from < at) press(Action::Right), from++;
    while (from > at) press(Action::Left), from--;
    press(Action::Accept);
  };
  int at = 0;
  for (char c : std::string("SAM")) letter(c - 'A', at);
  frame({});
  writeUi(tmp + "/riders_name.png", 1920, 1080);
  letter(30, at);  // Done
  CHECK(rs.handlebar().title == "New rider" && rs.handlebar().items[0].detail == "Sam", "capital first: %s", rs.handlebar().items[0].detail.c_str());
  press(Action::Down);
  press(Action::Right, 8);
  CHECK(rs.handlebar().items[1].detail == "8" && rs.handlebar().items[4].detail == "100 W" && rs.handlebar().items[2].detail == "40 kg",
        "at 8, a child's numbers: %s, %s", rs.handlebar().items[4].detail.c_str(), rs.handlebar().items[2].detail.c_str());
  frame({});
  writeUi(tmp + "/riders_edit.png", 1920, 1080);
  press(Action::Down, 7);
  press(Action::Right);
  CHECK(rs.handlebar().items[8].detail == "Trail dog", "a dog comes along: %s", rs.handlebar().items[8].detail.c_str());
  frame({});
  writeUi(tmp + "/riders_edit.png", 1920, 1080);
  press(Action::Down);
  press(Action::Accept);
  CHECK(ps.list.size() == 2 && ps.list[1].name == "Sam" && ps.list[1].young() && ps.last == 1, "saved and picked (%zu, %d)", ps.list.size(), ps.last);
  CHECK(ps.list[1].rides[kTodayCard].difficulty == 60, "today's trail turned down for them");
  {
    Profiles again;
    again.load();
    CHECK(again.list.size() == 2 && again.list[1].name == "Sam" && again.list[1].age == 8 && again.list[1].companion == 1, "on disk too");
  }

  // Given some rides, their line says so.
  for (int i = 3; i >= 0; i--) {
    RideSummary r;
    r.start = now - i * 3 * 86400L - 60, r.workout = "Today's trail", r.seconds = 900, r.distance = 3000, r.climbed = 60;
    r.avgPower = 40, r.normPower = 45, r.maxPower = 120, r.ftp = 100;
    saveRide(ps.ridesDir(ps.list[1]), r);
  }
  rs.open(sfx::Mix{}, now);
  frame({});
  writeUi(tmp + "/riders_list.png", 1920, 1080);

  // Change on the handlebars: weight.
  touch(MenuEvent::Choose, 3);
  CHECK(rs.handlebar().title == "Sam", "changing %s", rs.handlebar().title.c_str());
  touch(MenuEvent::Choose, 2);
  CHECK(rs.handlebar().layout == GameMenu::Value, "a value to step");
  touch(MenuEvent::Less);
  touch(MenuEvent::Act);
  CHECK(rs.handlebar().items[2].detail == "39 kg", "%s", rs.handlebar().items[2].detail.c_str());
  touch(MenuEvent::Back);
  CHECK(ps.list[1].riderKg == 40, "back without saving leaves them as they were");

  // Sound.
  touch(MenuEvent::Choose, 5);
  CHECK(rs.handlebar().title == "Sound", "%s", rs.handlebar().title.c_str());
  press(Action::Down);
  press(Action::Left, 3);
  CHECK(rs.mixChanged() && std::abs(rs.mix().master - 0.5f) < 0.01f && !rs.mixChanged(), "volume down three: %.2f", rs.mix().master);
  frame({});
  writeUi(tmp + "/riders_sound.png", 1920, 1080);
  press(Action::Back);

  // Their rides, and picking.
  CHECK(touch(MenuEvent::Choose, 4) == RidersScreen::Go::History, "rides and bests");
  HistoryScreen hist(hud);
  hist.open(ps, now);
  CHECK(hist.handlebar().items.size() == 4, "a young rider has stickers too");
  for (int i = 0; i < 4; i++) {
    ui2d::begin(1920, 1080, 0.03f);
    CHECK(!hist.frame(in, {{MenuEvent::Choose, i, 0}}), "a page");
    writeUi(tmp + "/riders_history_" + std::to_string(i) + ".png", 1920, 1080);
  }
  CHECK(hist.frame(in, {{MenuEvent::Back, 0, 0}}), "Back leaves");
  CHECK(touch(MenuEvent::Choose, 0) == RidersScreen::Go::Ride && ps.last == 0, "Alex rides");

  // Remove Sam: asks twice.
  press(Action::Down);
  press(Action::Camera);
  CHECK(rs.handlebar().title == "Sam", "Y changes the rider under the cursor: %s", rs.handlebar().title.c_str());
  touch(MenuEvent::Choose, 10);
  CHECK(ps.list.size() == 2, "sure?");
  touch(MenuEvent::Choose, 10);
  CHECK(ps.list.size() == 1 && ps.list[0].name == "Alex" && ps.last == 0, "gone");
  touch(MenuEvent::Choose, 2);
  CHECK(rs.handlebar().items.size() == 10, "the last rider can't be removed");

  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

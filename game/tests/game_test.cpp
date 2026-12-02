// The phase 1 game, headless, driven by actions as a gamepad would: the
// ride screen comes up, Right and A start a ride, shifting moves the gear,
// pause stops the ride and the bridge's pause tap resumes it, B asks
// before ending, and A ends it back to the ride screen. Leaves pictures of
// the menu and the riding HUD (game_menu.png, game_ride.png).
#include <cstdio>
#include <filesystem>

#include "control.h"
#include "draw2d.h"
#include "game.h"
#include "paths.h"
#include "raster2d.h"
#include "test_env.h"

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

struct Pad {
  Input in;
  double t = 0;
  TrainerGame* g = nullptr;
  // One frame with these actions held (and nothing the frame before).
  void frame(std::initializer_list<Action> held = {}, float dt = 1.0f / 30) {
    Input::Held h{};
    for (Action a : held) h[size_t(a)] = true;
    t += dt;
    in.update(h, t);
    g->update(in, dt);
    ui2d::begin(1920, 1080, dt);
    g->drawUi();
    // Let go, so the next press is a new one.
    t += 0.001;
    in.update(Input::Held{}, t);
  }
  void press(Action a) { frame({a}); }
};

int main() {
  setDataRoot(TRAINER_ROOT);
  std::string dir = std::string(TEST_TMP) + "/game_test_save";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  setSaveRoot(dir);

  TrainerGame game;
  std::string err;
  CHECK(game.init(Quality::Low, &err), "init: %s", err.c_str());
  if (failures) return 1;
  Pad pad;
  pad.g = &game;
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "starts on the ride screen");
  CHECK(ui2d::vertices().size() > 3000, "the menu drew %zu vertices", ui2d::vertices().size());
  writeUi(std::string(TEST_TMP) + "/game_menu.png", 1920, 1080);

  pad.press(Action::Right);  // Rolling hills
  pad.press(Action::Accept);
  CHECK(game.state() == TrainerGame::State::Loading, "A starts building the ride");
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Riding, "then rides");
  CHECK(game.gear() == kNeutralGear, "in the middle gear: %d", game.gear());
  for (int i = 0; i < 300; i++) pad.frame();  // ten seconds
  float s = game.world().ride().s;
  CHECK(s > 20, "rode %.1f m in ten seconds", s);

  pad.press(Action::ShiftUp);
  pad.press(Action::ShiftUp);
  pad.press(Action::ShiftDown);
  CHECK(game.gear() == kNeutralGear + 1, "two up and one down: gear %d", game.gear());
  CHECK(game.display().screen == GameDisplay::Riding && game.display().gear == kNeutralGear + 1 &&
            game.display().gearCount == kGears,
        "the bridge is told the gear");
  writeUi(std::string(TEST_TMP) + "/game_ride.png", 1920, 1080);

  pad.press(Action::Pause);
  CHECK(game.paused() && game.display().screen == GameDisplay::Paused, "Menu pauses");
  s = game.world().ride().s;
  for (int i = 0; i < 30; i++) pad.frame();
  CHECK(game.world().ride().s == s, "paused, the rider stays put");
  pad.in.tap(Action::Pause);  // the bridge's pause tap, from its own thread
  pad.frame();
  CHECK(!game.paused(), "the bridge's pause tap resumes");

  for (int i = 0; i < 600; i++) pad.frame();  // past the first 50 m, which aren't worth asking about
  CHECK(game.world().ride().distance > 50, "rode %.0f m", game.world().ride().distance);
  pad.press(Action::Back);
  CHECK(game.state() == TrainerGame::State::Riding && game.display().screen == GameDisplay::Paused,
        "B asks before ending");
  pad.press(Action::Back);
  CHECK(game.state() == TrainerGame::State::Riding && game.display().screen == GameDisplay::Riding, "B again rides on");
  pad.press(Action::Back);
  pad.press(Action::Accept);
  CHECK(game.state() == TrainerGame::State::Menu, "A ends it, back to the ride screen");
  CHECK(game.display().screen == GameDisplay::Menu, "the bridge is told");
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

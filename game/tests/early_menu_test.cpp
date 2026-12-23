// The ride screen before there's a world behind it (TrainerGame::
// beginBackdrop, as the Xbox app starts): the menu works while the ride
// behind it is still being built, that ride is put in place once it's
// ready and the host's renderer is, and picking a ride first calls it off,
// soon and with nothing left on the GPU. Writes the early screen to
// early_menu.png for a person to look at.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>

#include "draw2d.h"
#include "game.h"
#include "load_log.h"
#include "meshes.h"
#include "paths.h"
#include "profile.h"
#include "raster2d.h"
#include "ride_menu.h"
#include "threads.h"
#include "title_card.h"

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

namespace {
std::atomic<int> gMeshes{0};  // on the "GPU" now
std::atomic<unsigned> gNext{1};

struct Host {
  TrainerGame& g;
  Input in;
  double t = 0;
  void frame(std::initializer_list<Action> down = {}) {
    Input::Held h{};
    for (Action a : down) h[size_t(a)] = true;
    t += 1.0 / 30;
    in.update(h, t);
    ui2d::begin(1920, 1080, 1.0f / 30);
    g.update(in, 1.0f / 30);
    if (!g.worldUp()) drawMenuLand();
    g.drawUi();
    g.display();
    g.where();
    g.handlebarMenu();
  }
  void press(Action a) { frame({a}), frame(); }
};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int main() {
  setDataRoot(TRAINER_ROOT);
  const std::string dir = std::string(TEST_TMP) + "/early_menu_test_save";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  setSaveRoot(dir);
  static MeshBackend counting;
  counting.upload = [](const Mesh&) { return gMeshes++, unsigned(gNext++); };
  counting.unload = [](unsigned) { gMeshes--; };
  setMeshBackend(&counting);

  // Rows: called off part way, they stop and the caller hears of it.
  {
    std::atomic<bool> off{false};
    std::atomic<int> rows{0};
    bool threw = false;
    watchForCallingOff(&off);
    try {
      parallelRows(100000, [&](int) {
        if (++rows == 50) off = true;
      });
    } catch (const CalledOff&) {
      threw = true;
    }
    watchForCallingOff(nullptr);
    CHECK(threw && rows < 100000, "called off after %d rows", rows.load());
    stopIfCalledOff();  // (nothing to watch now: no throw)
  }

  std::string err;
  {
    TrainerGame game;
    CHECK(game.init(Quality::Low, &err, false), "init: %s", err.c_str());
    game.beginBackdrop();
    Host host{game};
    host.frame();
    CHECK(!game.worldUp() && game.state() == TrainerGame::State::Menu, "the ride screen is up with no world yet");
    CHECK(ui2d::vertices().size() > 3000, "and drawn: %zu vertices", ui2d::vertices().size());
    CHECK(writeUi(std::string(TEST_TMP) + "/early_menu.png", 1920, 1080), "early_menu.png");
    host.press(Action::Down), host.press(Action::Down), host.press(Action::Up);
    // Built, but the renderer isn't ready: not yet.
    while (!game.world().behindReady()) host.frame(), std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (int i = 0; i < 5; i++) host.frame();
    CHECK(!game.world().hasStage(), "waits for the renderer");
    game.worldReady = true;
    int frames = 0;
    while (!game.worldUp() && frames < 200) host.frame(), frames++;
    CHECK(game.worldUp() && frames > 10, "the world comes up %d frames later, warmed up a little each frame", frames);
    CHECK(!game.world().behind(), "nothing left under way");
    // A on any card's name starts it: the tour and today's trail opened the place picker instead.
    {
      const int was = game.profile().lastCard;
      RideMenu menu(game.profiles(), game.hud());
      for (int card = 0; card <= kTodayCard; card++) {
        game.profile().lastCard = card;
        menu.open();
        Input in;
        in.tap(Action::Accept);
        in.update({}, 1);
        ui2d::begin(1920, 1080, 1.0f / 30);
        const MenuResult r = menu.frame(in, {});
        CHECK(r.start && r.card == card && !menu.picking(), "A starts card %d (got %d)", card, r.start ? r.card : -1);
      }
      game.profile().lastCard = was;
    }
    const float s = game.world().ride().s;
    for (int i = 0; i < 30; i++) host.frame();
    CHECK(game.world().ride().s > s, "and rides itself behind the menu");
    game.shot(1920, 1080);

    // A ride picked with the world up, as ever; then back to the ride screen at once, with that built again behind it.
    host.press(Action::Accept);
    for (int i = 0; i < 5 && game.state() != TrainerGame::State::Riding; i++) host.frame();
    CHECK(game.state() == TrainerGame::State::Riding, "a ride starts");
    host.press(Action::Pause), host.press(Action::Back);
    for (int i = 0; i < 5 && game.state() == TrainerGame::State::Riding; i++) host.press(Action::Accept);
    for (int i = 0; i < 5 && game.state() != TrainerGame::State::Menu; i++) host.press(Action::Accept);
    CHECK(game.state() == TrainerGame::State::Menu && !game.worldUp() && game.world().behind(), "back at the ride screen before its world is");

    // Picked while it's still being built: called off, soon.
    const double from = now();
    host.press(Action::Accept);
    for (int i = 0; i < 5 && game.state() != TrainerGame::State::Riding; i++) host.frame();
    CHECK(game.state() == TrainerGame::State::Riding && !game.world().behind() && game.worldUp(), "straight into the ride");
    std::printf("a ride picked early was ready in %.1f s\n", now() - from);
    for (int i = 0; i < 60; i++) host.frame();
    CHECK(game.world().ride().s > 0, "and rolling");
  }

  // Called off at every stage of its build: quick, and nothing left on the GPU.
  for (int ms : {0, 400, 1500, 6000}) {
    double took = 0;
    {
      TrainerGame game;
      CHECK(game.init(Quality::Low, &err, false), "init: %s", err.c_str());
      const int bare = gMeshes;
      game.beginBackdrop();
      std::this_thread::sleep_for(std::chrono::milliseconds(ms));
      const double from = now();
      // (Another begun: the first is called off as a ride's own build would.)
      game.world().beginBehind(defaultSpec(Mode::Climb), false, Quality::Low, ShotView::Chase);
      took = now() - from;
      CHECK(gMeshes == bare, "called off after %d ms: %d meshes left on the GPU", ms, gMeshes - bare);
    }  // (and the second by closing the game)
    std::printf("called off after %d ms: stopped in %.2f s\n", ms, took);
    CHECK(took < 2.5, "called off after %d ms: took %.2f s to stop", ms, took);
  }
  setMeshBackend(nullptr);
  std::printf(failures ? "%d failures\n" : "early_menu_test: ok\n", failures);
  return failures ? 1 : 0;
}

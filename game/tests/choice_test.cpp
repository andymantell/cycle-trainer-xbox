// The ways to go, as the handlebar screen's arrows have them
// (TrainerGame::handlebarChoice): an easier line round an obstacle, taken
// and left again by touch and by key, and a fork, picked once. Nothing is
// on offer once it has gone by, or while paused; a touch that answers
// another choice does nothing.
#include <cstdio>
#include <filesystem>
#include <initializer_list>

#include "draw2d.h"
#include "game.h"
#include "line_choice.h"
#include "paths.h"
#include "test_env.h"

static int failures = 0;
#define CHECK(c, ...)                                             \
  do {                                                            \
    if (!(c)) {                                                   \
      std::printf("FAIL line %d: %s  ", __LINE__, #c);            \
      std::printf(__VA_ARGS__), std::printf("\n"), failures++;    \
    }                                                             \
  } while (0)

namespace {
struct Pad {
  TrainerGame& g;
  Input in;
  double t = 0;
  GameChoice bar;
  void frame(std::initializer_list<Action> held = {}) {
    Input::Held h{};
    for (Action a : held) h[size_t(a)] = true;
    in.update(h, t += 1.0 / 30);
    g.update(in, 1.0f / 30);
    ui2d::begin(1920, 1080, 1.0f / 30);
    g.drawUi();
    bar = g.handlebarChoice();
    in.update(Input::Held{}, t += 0.001);
  }
  void touch(int side, int id) {
    in.choiceTap({side, id});
    frame();
  }
  void goTo(float s) {
    g.world().scrub(s - g.world().ride().s);
    frame();
  }
  void ride(const WorkoutSpec& spec) {
    g.startRide(spec, kClassicCard);
    for (int i = 0; i < 10 && g.state() != TrainerGame::State::Riding; i++) frame();
    CHECK(g.state() == TrainerGame::State::Riding, "riding");
  }
};
}  // namespace

int main() {
  setDataRoot(TRAINER_ROOT);
  const std::string dir = std::string(TEST_TMP) + "/choice_test_save";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  setSaveRoot(dir);

  TrainerGame game;
  std::string err;
  CHECK(game.init(Quality::Low, &err), "init: %s", err.c_str());
  if (failures) return 1;
  Pad pad{game};

  // Round an obstacle.
  {
    WorkoutSpec spec = defaultSpec(Mode::Rolling);
    spec.seed = 7, spec.sameRoute = true, spec.bike = 1, spec.scenery = int(BiomeId::Autumn) + 1;
    pad.ride(spec);
    const auto& ways = game.world().stage().road.ways;
    CHECK(!ways.empty(), "a trail with a way round on it");
    if (ways.empty()) return 1;
    const Road::Way& w = ways[0];
    CHECK(!pad.bar.open, "no choice yet");
    pad.goTo(w.from - 30);
    CHECK(pad.bar.open && pad.bar.id > 0, "the arrows come up");
    CHECK(pad.bar.current == -w.side, "on the main line until told otherwise");
    CHECK((w.side < 0 ? pad.bar.left : pad.bar.right) == "Easier way" && (w.side < 0 ? pad.bar.right : pad.bar.left) == "Main line", "'%s', '%s'",
          pad.bar.left.c_str(), pad.bar.right.c_str());
    CHECK(pad.bar.title.find(" ahead") != std::string::npos, "%s", pad.bar.title.c_str());
    const int id = pad.bar.id;
    pad.touch(w.side, id + 1);
    CHECK(!w.taken, "a touch for another choice is nothing");
    pad.touch(w.side, id);
    CHECK(w.taken && pad.bar.current == w.side && pad.bar.id == id, "a touch takes the way round");
    CHECK(game.world().orbit == 0, "and doesn't turn the camera");
    pad.frame({w.side < 0 ? Action::Right : Action::Left});
    CHECK(!w.taken && pad.bar.current == -w.side, "the key takes the main line again");
    pad.touch(w.side, id);
    pad.frame({Action::Pause});
    CHECK(game.paused() && !pad.bar.open, "no arrows while paused");
    pad.frame({Action::Pause});
    pad.frame();
    CHECK(!game.paused() && pad.bar.open && pad.bar.id == id && pad.bar.current == w.side, "and the same ones after");
    pad.goTo(w.from + 1);
    CHECK(!pad.bar.open, "gone once it's too late");
    pad.touch(-w.side, id);
    CHECK(w.taken, "and so is a late touch");
  }

  // A fork.
  {
    WorkoutSpec spec = defaultSpec(Mode::Rolling);
    spec.route = "skimdalen", spec.bike = 1;
    pad.ride(spec);
    const Course& c = game.world().stage().course;
    CHECK(c.plan.forks.size() == 2, "it divides");
    if (c.plan.forks.size() != 2) return 1;
    const Curation::Fork first = c.plan.forks[0], other = c.plan.forks[1];
    pad.goTo(c.length - 400);
    CHECK(pad.bar.open && pad.bar.title == c.plan.junction + " ahead", "the arrows come up: %s", pad.bar.title.c_str());
    CHECK(pad.bar.current == first.side, "the first is the one ridden unless told otherwise");
    CHECK((other.side < 0 ? pad.bar.left : pad.bar.right) == other.name, "%s, %s", pad.bar.left.c_str(), pad.bar.right.c_str());
    pad.touch(other.side, pad.bar.id);
    CHECK(pad.bar.open && pad.bar.current == other.side, "picked, and shown to be");
    CHECK(!game.world().forkOpen(), "for good");
    for (int i = 0; i < 60; i++) pad.frame();
    CHECK(!pad.bar.open, "then the ride again");
    for (int i = 0; i < 4000 && game.world().stageIndex() == 0; i++) {
      if (game.world().ride().s < game.world().stage().course.length - 2) game.world().scrub(1e6f);
      pad.frame();
    }
    const std::vector<int> legs = game.world().legs();
    CHECK(legs.size() == 2 && legs[1] == other.stage, "and on the way that was picked");
  }

  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

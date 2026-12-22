// The phase 1 game, headless, driven by actions as a gamepad would: the
// ride screen comes up, Right and A start a ride, shifting moves the gear,
// pause stops the ride and the bridge's pause tap resumes it, B asks
// before ending, and A ends it back to the ride screen. Leaves pictures of
// the menu and the riding HUD (game_menu.png, game_ride.png). Then the
// same from the handlebars' menus alone: a card, a setting stepped, Start,
// and the pause menu ending the ride.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

#include "control.h"
#include "draw2d.h"
#include "game.h"
#include "http.h"
#include "ride_keep.h"
#include "paths.h"
#include "profile.h"
#include "raster2d.h"
#include "route.h"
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
  GameMenu bar;
  // One frame with these actions held (and nothing the frame before).
  void frame(std::initializer_list<Action> held = {}, float dt = 1.0f / 30) {
    Input::Held h{};
    for (Action a : held) h[size_t(a)] = true;
    t += dt;
    in.update(h, t);
    g->update(in, dt);
    ui2d::begin(1920, 1080, dt);
    g->drawUi();
    bar = g->handlebarMenu();  // as the hosts do, for the bridge
    // Let go, so the next press is a new one.
    t += 0.001;
    in.update(Input::Held{}, t);
  }
  void press(Action a) { frame({a}); }
  // A touch on the bridge's menu, answering the one it was last sent.
  void touch(MenuEvent::Kind k, int value = 0, int menu = -1) {
    in.menuTap({k, value, menu < 0 ? bar.id : menu});
    frame();
  }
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

  // Sound: the menu's moves are cues for the engine (heard on its next render).
  std::vector<float> lr(2 * 512);
  game.sound().render(lr.data(), 512);
  const int quiet = game.sound().voicesActive();
  pad.press(Action::Down);  // Rolling hills
  game.sound().render(lr.data(), 512);
  CHECK(game.sound().voicesActive() > quiet, "a menu move sounds (%d voices, %d before)", game.sound().voicesActive(), quiet);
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
  for (int i = 0; i < 20; i++) game.sound().render(lr.data(), 512);
  float peak = 0;
  for (float v : lr) peak = std::max(peak, std::fabs(v));
  CHECK(peak > 0.01f && peak <= 1, "riding is heard: peak %.3f", peak);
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

  // Inspecting: the d-pad moves the rider along the road, holding the ride;
  // left and right turn the camera; A rides on from there.
  s = game.world().ride().s;
  for (int i = 0; i < 60; i++) pad.frame({Action::Up});  // two seconds
  CHECK(game.paused() && game.world().ride().s > s + 40, "up moves on (%.0f m), the ride held", game.world().ride().s - s);
  s = game.world().ride().s;
  for (int i = 0; i < 15; i++) pad.frame({Action::Down});
  CHECK(game.world().ride().s < s && game.world().ride().s > s - 30, "down moves back, slowly at first (%.1f m)", s - game.world().ride().s);
  s = game.world().ride().s;
  for (int i = 0; i < 30; i++) pad.frame({Action::Left});
  CHECK(game.world().orbit < -80 && game.world().ride().s == s, "left looks round (%.0f degrees)", game.world().orbit);
  for (int i = 0; i < 30; i++) pad.frame();
  CHECK(game.world().ride().s == s && game.display().screen == GameDisplay::Paused, "let go, it stays there");
  pad.press(Action::Accept);
  CHECK(!game.paused() && game.world().orbit == 0, "A rides on");
  pad.press(Action::Up);
  CHECK(game.display().gear == kNeutralGear + 1, "the d-pad doesn't shift");
  pad.press(Action::Accept);

  for (int i = 0; i < 600; i++) pad.frame();  // past the first 50 m, which aren't worth asking about
  CHECK(game.world().ride().distance > 50, "rode %.0f m", game.world().ride().distance);
  pad.press(Action::Back);
  CHECK(game.state() == TrainerGame::State::Riding && game.display().screen == GameDisplay::Paused,
        "B asks before ending");
  pad.press(Action::Back);
  CHECK(game.state() == TrainerGame::State::Riding && game.display().screen == GameDisplay::Riding, "B again rides on");
  pad.press(Action::Back);
  pad.press(Action::Accept);
  CHECK(game.state() == TrainerGame::State::Loading, "A ends it: Loading straight away, not a freeze");
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "then back to the ride screen");
  CHECK(game.display().screen == GameDisplay::Menu, "the bridge is told");

  // With the pad: Right into the ride's settings, Left and Right change one,
  // B comes back to the list; a place is picked from the photographs.
  {
    pad.press(Action::Right);
    pad.press(Action::Right);  // Length
    pad.press(Action::Left);
    pad.press(Action::Back);
    CHECK(game.state() == TrainerGame::State::Menu && pad.bar.title == "What's the ride?" && pad.bar.selected == 2, "B leaves the settings, not the screen: %s, %d",
          pad.bar.title.c_str(), pad.bar.selected);
    pad.press(Action::Down);
    pad.press(Action::Up);
    CHECK(pad.bar.selected == 2, "up and down the list again: %d", pad.bar.selected);
    int w = 0, h = 0, v = 0;
    CHECK(!ui2d::pictures(&w, &h, &v).empty() && w % 6 == 0 && (h / (w / 6 * 7 / 10)) * 6 >= sceneryChoices(),
          "a photograph for each of the %d places (%d x %d)", sceneryChoices(), w, h);
  }

  // The menu's other pages, as the hosts open them for a picture (--screen).
  {
    CHECK(!game.openPage("menu"), "the ride screen isn't one of its pages");
    CHECK(game.openPage("places"), "the places");
    pad.frame();
    CHECK(pad.bar.title == "Where to ride?", "--screen places: %s", pad.bar.title.c_str());
    pad.touch(MenuEvent::Back);
    game.openPage("riders");
    pad.frame();
    CHECK(pad.bar.title == "Who's riding?", "--screen riders: %s", pad.bar.title.c_str());
    pad.press(Action::Accept);
    CHECK(pad.bar.title == "What's the ride?" && pad.bar.selected == 2, "and back: %s, %d", pad.bar.title.c_str(), pad.bar.selected);
  }

  // From the handlebars.
  CHECK(pad.bar.layout == GameMenu::Cards && pad.bar.items.size() == 16 && pad.bar.items[0].label == "Today's trail" &&
            pad.bar.items[2].label == "Rolling hills",
        "the bridge shows the cards (%d, %zu)", int(pad.bar.layout), pad.bar.items.size());
  CHECK(pad.bar.selected == 2, "on the card ridden last: %d", pad.bar.selected);
  int cardsId = pad.bar.id;
  pad.touch(MenuEvent::Focus, 3);
  CHECK(pad.bar.id == cardsId && pad.bar.selected == 3, "paging the cards moves the TV's card, same menu");
  pad.touch(MenuEvent::Choose, 0, cardsId + 7);
  CHECK(pad.bar.layout == GameMenu::Cards, "a touch on another menu is ignored");
  pad.touch(MenuEvent::Choose, 5);
  CHECK(pad.bar.layout == GameMenu::Cards && pad.bar.id != cardsId && pad.bar.title == "Where to ride?" &&
            pad.bar.back && pad.bar.items.size() == 16 && pad.bar.items[0].label == "Mixed" &&
            pad.bar.items[3].label == "Red rock canyon",
        "Select gives the scenery, a screen of its own: %s, %zu", pad.bar.title.c_str(), pad.bar.items.size());
  const int sceneryId = pad.bar.id;
  writeUi(std::string(TEST_TMP) + "/game_places.png", 1920, 1080);
  pad.touch(MenuEvent::Focus, 4);
  CHECK(pad.bar.id == sceneryId && pad.bar.selected == 4, "paging the scenery moves the TV's tile: %d", pad.bar.selected);
  pad.touch(MenuEvent::Back);
  CHECK(pad.bar.layout == GameMenu::Cards && pad.bar.title == "What's the ride?", "Back from the scenery: the rides");
  pad.touch(MenuEvent::Choose, 5);
  CHECK(pad.bar.selected == 4, "the scenery is kept: %d", pad.bar.selected);
  pad.touch(MenuEvent::Choose, 3);
  CHECK(pad.bar.layout == GameMenu::List && pad.bar.title == "Intervals" && pad.bar.back && pad.bar.action == "Start",
        "choosing a place gives the card's settings: %s", pad.bar.title.c_str());
  bool sceneryListed = false;
  for (const GameMenu::Item& it : pad.bar.items) sceneryListed = sceneryListed || it.label == "Place";
  CHECK(!sceneryListed, "the settings no longer list the scenery");
  pad.touch(MenuEvent::Back);
  CHECK(pad.bar.title == "Where to ride?" && pad.bar.selected == 3, "Back from the settings: the scenery, as picked");
  pad.touch(MenuEvent::Choose, 3);
  CHECK(!pad.bar.items.empty() && pad.bar.items[0].label == "Efforts", "first setting %s",
        pad.bar.items.empty() ? "-" : pad.bar.items[0].label.c_str());
  const std::string efforts = pad.bar.items.empty() ? "" : pad.bar.items[0].detail;
  pad.touch(MenuEvent::Choose, 0);
  CHECK(pad.bar.layout == GameMenu::Value && pad.bar.title == "Efforts" && pad.bar.items.size() == 1,
        "a setting opens as a value");
  pad.touch(MenuEvent::More);
  CHECK(!pad.bar.items.empty() && std::atoi(pad.bar.items[0].label.c_str()) == std::atoi(efforts.c_str()) + 1,
        "plus steps it: %s to %s", efforts.c_str(), pad.bar.items.empty() ? "-" : pad.bar.items[0].label.c_str());
  pad.touch(MenuEvent::Act);
  CHECK(pad.bar.layout == GameMenu::List && pad.bar.items[0].detail == std::to_string(std::atoi(efforts.c_str()) + 1),
        "Done goes back to the list, showing the new value: %s", pad.bar.items[0].detail.c_str());
  pad.touch(MenuEvent::Act);
  CHECK(game.state() == TrainerGame::State::Loading, "Start starts the ride");
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Riding, "riding Intervals");
  for (int i = 0; i < 900; i++) pad.frame();
  pad.in.tap(Action::Pause);
  pad.frame();
  CHECK(game.display().screen == GameDisplay::Paused && pad.bar.layout == GameMenu::List && pad.bar.title == "Paused",
        "paused, the bridge gets the pause menu");
  pad.touch(MenuEvent::Choose, 1);
  CHECK(pad.bar.title == "End the ride?", "End the ride asks first");
  pad.touch(MenuEvent::Choose, 1);
  CHECK(game.state() == TrainerGame::State::Riding && pad.bar.title == "Paused", "Keep riding goes back");
  pad.touch(MenuEvent::Choose, 1);
  pad.touch(MenuEvent::Choose, 0);
  CHECK(game.state() == TrainerGame::State::Loading && pad.bar.title == "Loading...",
        "End it: the bridge says Loading straight away");
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu && pad.bar.layout == GameMenu::Cards, "End it: back to the cards (%d, %d, %s)", int(game.state()), int(pad.bar.layout), pad.bar.title.c_str());

  // A ride long enough to keep: the results, then the ride screen. No
  // handlebar bridge to take it to the phone, so no Strava question.
  auto rideFor = [&](int frames) {
    pad.press(Action::Accept);
    pad.frame();
    pad.frame();
    game.countAsReal();
    for (int i = 0; i < frames; i++) pad.frame();
    pad.in.tap(Action::Pause);
    pad.frame();
    pad.touch(MenuEvent::Choose, 1);  // End the ride
    pad.touch(MenuEvent::Choose, 0);  // End it
  };
  Profile& me = game.profiles().list[size_t(game.profiles().last)];
  const std::string rides = game.profiles().ridesDir(me);
  const size_t before = loadRides(rides).size();
  rideFor(2400);  // eighty seconds
  CHECK(game.state() == TrainerGame::State::Results && game.display().screen == GameDisplay::Finished,
        "a long ride ends on its results (%d)", int(game.state()));
  CHECK(loadRides(rides).size() == before + 1, "and is kept (%zu rides)", loadRides(rides).size());
  CHECK(pad.bar.layout == GameMenu::List && pad.bar.title == "How did that feel?" && pad.bar.items.size() == 3 && pad.bar.back,
        "the bridge asks how it felt (%d, %s)", int(pad.bar.layout), pad.bar.title.c_str());
  CHECK(game.shown().newBests >= 3, "the first real ride sets bests: %d", game.shown().newBests);
  CHECK(std::filesystem::exists(rides + "/bests.json"), "kept");
  CHECK(game.shown().week.rfind("1 of 3 rides", 0) == 0, "the week: %s", game.shown().week.c_str());
  CHECK(game.shown().load > 0 && !game.shown().young, "and its training load");
  // The gamepad lights an answer; then a touch on the handlebars says it.
  pad.press(Action::Right);
  CHECK(game.shown().feel == Feel::AboutRight, "starts in the middle");
  pad.press(Action::Right);
  CHECK(game.shown().feel == Feel::TooHard && pad.bar.selected == 2, "then too hard");
  writeUi(std::string(TEST_TMP) + "/game_results.png", 1920, 1080);
  const int card = me.lastCard, difficulty = me.rides[size_t(card)].difficulty, intensity = me.rides[size_t(card)].intensity;
  pad.touch(MenuEvent::Choose, 0);
  CHECK(loadRides(rides).back().feel == Feel::TooEasy, "too easy, kept with the ride");
  CHECK(me.rides[size_t(card)].difficulty == difficulty + 10 || me.rides[size_t(card)].intensity == intensity + 5,
        "and harder next time: %d, %d", me.rides[size_t(card)].difficulty, me.rides[size_t(card)].intensity);
  CHECK(game.state() == TrainerGame::State::Loading, "Done: Loading straight away");
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu && pad.bar.layout == GameMenu::Cards, "Done: back to the cards");

  // With the handlebar bridge there (a stand-in that takes whatever it's
  // sent): the question, on the bridge and the TV.
  std::mutex sentM;
  std::vector<HttpRequest> sent;
  setHttp([&](const HttpRequest& r) {
    std::lock_guard<std::mutex> l(sentM);
    sent.push_back(r);
    HttpResponse a;
    a.status = 200;
    return a;
  });
  auto sentCount = [&] {
    std::lock_guard<std::mutex> l(sentM);
    return sent.size();
  };
  auto waitForShare = [&] {
    for (int i = 0; i < 300 && (game.share().step() == RideShare::Step::Sending || game.picturing()); i++) {
      pad.frame();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  };
  game.setBridgeAddress("192.168.0.14");
  rideFor(2400);
  CHECK(game.state() == TrainerGame::State::Results && pad.bar.layout == GameMenu::List &&
            pad.bar.title == "Save to Strava?" && pad.bar.items.size() == 2,
        "asks whether it goes to Strava (%s)", pad.bar.title.c_str());
  const long start = game.results().start;
  const std::string fit = "/" + std::to_string(start) + ".fit";
  CHECK(std::filesystem::exists(rides + fit), "its FIT file is beside the rides");
  writeUi(std::string(TEST_TMP) + "/game_results_strava.png", 1920, 1080);

  // Yes: the picture first, as the host would take it, then both to the bridge.
  pad.touch(MenuEvent::Choose, 0);
  CHECK(game.picturing() && game.shotWanted().empty(), "yes: the picture's frame, settling first");
  for (int i = 0; i < 10 && game.shotWanted().empty(); i++) pad.frame();
  const std::string picture = game.shotWanted();
  CHECK(picture == rides + "/" + std::to_string(start) + ".jpg", "the picture goes beside the rides: %s", picture.c_str());
  writeUi(std::string(TEST_TMP) + "/game_ride_picture.png", 1920, 1080);
  {
    std::ofstream f(picture, std::ios::binary);
    f << "\xFF\xD8 a picture";
  }
  game.shotTaken(true);
  CHECK(!game.picturing(), "taken");
  waitForShare();
  CHECK(game.share().step() == RideShare::Step::Sent && sentCount() == 2, "sent the ride and its picture (%d, %zu)",
        int(game.share().step()), sentCount());
  if (sentCount() == 2) {
    const std::string q = "http://192.168.0.14/upload?id=" + std::to_string(start);
    CHECK(sent[0].method == "POST" && sent[0].url.rfind(q + "&kind=fit&size=", 0) == 0, "the FIT file: %s", sent[0].url.c_str());
    CHECK(sent[1].url.rfind(q + "&kind=jpg&size=", 0) == 0 && sent[1].body.find("a picture") != std::string::npos,
          "then the picture: %s", sent[1].url.c_str());
  }
  CHECK(game.share().pageUrl() == "http://192.168.0.14/ride", "the QR code's page: %s", game.share().pageUrl().c_str());
  CHECK(pad.bar.layout == GameMenu::Summary && pad.bar.title == "On your phone" && pad.bar.items.size() == 3 &&
            pad.bar.items[0].detail == "192.168.0.14/ride",
        "the bridge says where to look: %s", pad.bar.title.c_str());
  writeUi(std::string(TEST_TMP) + "/game_results_shared.png", 1920, 1080);
  pad.touch(MenuEvent::Act);
  CHECK(pad.bar.title == "How did that feel?", "then how it felt: %s", pad.bar.title.c_str());
  pad.touch(MenuEvent::Back);
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "Done");

  // A host that never takes the picture: the ride goes without one.
  rideFor(2400);
  pad.press(Action::Accept);
  waitForShare();
  CHECK(game.share().step() == RideShare::Step::Sent && sentCount() == 3 && sent[2].url.find("kind=fit") != std::string::npos,
        "no picture: the FIT file alone (%zu)", sentCount());
  pad.press(Action::Accept);  // seen the code
  pad.press(Action::Accept);  // nothing to say about it
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "A: done");

  // The bridge not answering: said so, and Done still goes.
  setHttp([](const HttpRequest&) {
    HttpResponse a;
    a.error = "timed out";
    return a;
  });
  rideFor(2400);
  pad.press(Action::Accept);
  waitForShare();
  CHECK(game.share().step() == RideShare::Step::Failed && game.share().error() == "timed out" &&
            pad.bar.title == "Couldn't send it",
        "a failed send says so (%s)", game.share().error().c_str());
  writeUi(std::string(TEST_TMP) + "/game_results_share_failed.png", 1920, 1080);
  pad.press(Action::Accept);
  pad.press(Action::Accept);
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "Done after a failed send");

  // No, from the gamepad: nothing sent.
  setHttp([&](const HttpRequest& r) {
    std::lock_guard<std::mutex> l(sentM);
    sent.push_back(r);
    return HttpResponse{};
  });
  const size_t had = sentCount();
  rideFor(2400);
  pad.press(Action::Back);
  for (int i = 0; i < 60; i++) pad.frame();
  CHECK(game.state() == TrainerGame::State::Results && sentCount() == had && game.share().step() == RideShare::Step::Idle,
        "B says no; nothing goes to the bridge");
  pad.press(Action::Accept);
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "A: done");

  // No bridge: no question.
  game.setBridgeAddress("");
  rideFor(2400);
  CHECK(game.state() == TrainerGame::State::Results && pad.bar.title == "How did that feel?", "no bridge, no question");
  pad.press(Action::Accept);
  pad.frame();
  pad.frame();
  setHttp(nullptr);

  // The scenery tour: its card starts it (no ride logged), LB/RB step
  // through the stops, B ends it with its report on screen and on disk,
  // and A goes back to the ride screen.
  {
    WorkoutSpec ts = defaultSpec(Mode::Rolling);
    game.startRide(ts, kTourCard);
    pad.frame();
    pad.frame();
    CHECK(game.state() == TrainerGame::State::Riding && game.touring(), "the tour rides");
    const int stop0 = game.world().tour().stop;
    // Every frame's full timings (the hosts' framePerf), for the
    // performance report that goes to the bridge at the end.
    PerfSample ps;
    ps.frameMs = 16.7f, ps.cpuUpdateMs = 3, ps.cpuRenderMs = 13, ps.waitMs = 9;
    for (int i = 0; i < kPerfPasses; i++) ps.gpu[i] = 11.0f / 6;
    ps.gpu[kPerfGpuTotal] = 11;
    std::string perfUrl, perfBody;
    setHttp([&](const HttpRequest& r) {
      perfUrl = r.url, perfBody = r.body;
      return HttpResponse{200, "ok", ""};
    });
    game.setBridgeAddress("192.168.0.14");
    for (int i = 0; i < 90; i++) pad.frame(), game.framePerf(ps);
    pad.press(Action::ShiftUp);
    CHECK(game.world().tour().stop == stop0 + 1, "RB: the next stop (%d)", game.world().tour().stop);
    for (int i = 0; i < 90; i++) pad.frame(), game.framePerf(ps);
    pad.press(Action::Back);
    CHECK(game.state() == TrainerGame::State::Results, "B ends the tour: its report");
    CHECK(std::filesystem::exists(dir + "/scenery-tour.txt"), "the report saved");
    CHECK(std::filesystem::exists(dir + "/perf-report.txt"), "the performance report saved");
    CHECK(game.lastPerfReport().find("report: Scenery tour (ended part way)") != std::string::npos, "perf report: %s",
          game.lastPerfReport().substr(0, 200).c_str());
    CHECK(game.lastPerfReport().find("in 2 sections") != std::string::npos, "a section a stop");
    for (int i = 0; i < 100 && game.perfShare().step() == PerfShare::Step::Sending; i++) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      pad.frame();
    }
    CHECK(game.perfShare().step() == PerfShare::Step::Sent, "the report went to the bridge");
    CHECK(perfUrl.rfind("http://192.168.0.14/perf?id=", 0) == 0, "to /perf: %s", perfUrl.c_str());
    CHECK(perfBody.find("TRAILHEAD PERFORMANCE REPORT") != std::string::npos, "the report itself");
    game.setBridgeAddress("");
    CHECK(pad.bar.title == "Scenery tour done", "the bridge says so: %s", pad.bar.title.c_str());
    writeUi(std::string(TEST_TMP) + "/game_tour_report.png", 1920, 1080);
    pad.press(Action::Accept);
    pad.frame();
    pad.frame();
    CHECK(game.state() == TrainerGame::State::Menu && !game.touring(), "A: back to the ride screen");
    setHttp(nullptr);
  }

  // Today's trail: choose it, start it. The road is laid the same for
  // everyone, and the rider's own weight and FTP go on it.
  {
    pad.touch(MenuEvent::Choose, 0);
    CHECK(pad.bar.layout == GameMenu::List && pad.bar.title == "Today's trail" && pad.bar.items.size() == 1 &&
              pad.bar.items[0].detail == "15 min",
          "nothing to set, only what it is: %s, %zu", pad.bar.title.c_str(), pad.bar.items.size());
    pad.touch(MenuEvent::Back);
    CHECK(pad.bar.title == "What's the ride?", "Back: the rides");
    writeUi(std::string(TEST_TMP) + "/game_today_menu.png", 1920, 1080);
    game.profile().riderKg = 40;
    pad.touch(MenuEvent::Choose, 0);
    pad.touch(MenuEvent::Act);
    pad.frame();
    pad.frame();
    CHECK(game.state() == TrainerGame::State::Riding, "today's trail rides");
    CHECK(game.world().stage().course.bike == Bike::Mtb, "a trail");
    CHECK(game.world().params().mass == game.profile().mass(), "the rider's own weight: %.0f kg", game.world().params().mass);
    CHECK(game.rideName() == "Today's trail", "called %s", game.rideName().c_str());
    CHECK(game.world().stage().course.name.rfind("Today's trail", 0) == 0, "and its stages: %s", game.world().stage().course.name.c_str());
    CHECK(!game.finished(), "15 minutes to go");
    for (int i = 0; i < 1900 && !game.finished(); i++) game.update(pad.in, 0.5f);
    CHECK(game.world().ride().time >= 900 && game.world().ride().time < 901, "after %.0f s", game.world().ride().time);
    pad.frame();
    CHECK(game.finished() && game.state() == TrainerGame::State::Riding, "15 minutes: done, and rides on");
    writeUi(std::string(TEST_TMP) + "/game_today_done.png", 1920, 1080);
    pad.press(Action::Back);
    pad.press(Action::Accept);
    pad.frame();
    pad.frame();
  }

  // A named route: its own screen in place of the scenery, then its places
  // and its finish as the rider gets to them.
  {
    if (game.state() == TrainerGame::State::Results) pad.press(Action::Accept), pad.frame(), pad.frame();
    CHECK(game.state() == TrainerGame::State::Menu, "back on the ride screen");
    pad.touch(MenuEvent::Choose, 4);
    CHECK(pad.bar.title == "Which route?" && pad.bar.items.size() == routes().size() && pad.bar.items.size() == 12,
          "the routes: %s, %zu", pad.bar.title.c_str(), pad.bar.items.size());
    CHECK(pad.bar.items[0].detail.rfind("Trail", 0) == 0, "trails first: %s", pad.bar.items[0].detail.c_str());
    writeUi(std::string(TEST_TMP) + "/game_routes.png", 1920, 1080);
    int at = -1;
    for (size_t i = 0; i < pad.bar.items.size(); i++)
      if (pad.bar.items[i].label == "Kitsune Trail") at = int(i);
    pad.touch(MenuEvent::Choose, at);
    CHECK(pad.bar.layout == GameMenu::List && pad.bar.title == "Kitsune Trail", "its settings: %s", pad.bar.title.c_str());
    for (const GameMenu::Item& it : pad.bar.items)
      CHECK(it.label != "Bike" && it.label != "Place" && it.label != "Route", "a route sets its own %s", it.label.c_str());
    pad.touch(MenuEvent::Act);
    pad.frame();
    pad.frame();
    CHECK(game.state() == TrainerGame::State::Riding && game.rideName() == "Kitsune Trail", "riding %s", game.rideName().c_str());
    const Route* r = findRoute("kitsune_trail");
    CHECK(game.world().stage().course.length == r->stages[0].length && game.world().stage().course.biome == r->biome(), "the route itself");
    CHECK(game.profile().rides[kClassicCard].route == "kitsune_trail", "kept for next time");
    const auto& places = r->stages[0].plan.places;
    CHECK(!places.empty(), "it has places");
    game.world().scrub(places[0].at + 1 - game.world().ride().s);
    pad.frame();
    CHECK(game.placesPassed() == 1, "the first place is said: %zu", game.placesPassed());
    writeUi(std::string(TEST_TMP) + "/game_route_place.png", 1920, 1080);
    // A named section, timed from end to end; one looked through isn't.
    const auto& sections = r->stages[0].plan.sections;
    CHECK(sections.size() == 1, "it has a named section");
    game.world().scrub(sections[0].from - 2 - game.world().ride().s);
    const float before = game.world().ride().time;
    for (int i = 0; i < 1500 && game.sectionTime() < 0; i++) game.update(pad.in, 0.2f);
    CHECK(game.sectionTime() > 20 && game.sectionTime() <= game.world().ride().time - before, "%s in %.1f s of %.1f", sections[0].name.c_str(), game.sectionTime(),
          game.world().ride().time - before);
    // On to the last stage, and over the line.
    for (int i = 0; i < 4000 && game.world().stageIndex() + 1 < int(r->stages.size()); i++) {
      const Course& c = game.world().stage().course;
      if (game.world().ride().s < c.length - 2) game.world().scrub(1e6f);
      pad.frame();
    }
    CHECK(!game.finished(), "not there yet");
    game.world().scrub(r->stages.back().plan.finish + 1 - game.world().ride().s);
    pad.frame();
    CHECK(game.finished() && game.state() == TrainerGame::State::Riding, "the finish, and the trail carries on (stage %d, %.0f m of %.0f, line at %.0f)",
          game.world().stageIndex() + 1, game.world().ride().s, game.world().stage().course.length, game.world().stage().course.plan.finish);
  }

  // Looked along from the d-pad... (scrub() straight on the world isn't, but
  // the time is made up either way): the route's time is a best to beat.
  game.countAsReal();
  pad.press(Action::Back);
  pad.press(Action::Accept);
  if (game.state() == TrainerGame::State::Results) pad.press(Action::Accept);
  pad.frame();
  pad.frame();
  CHECK(game.state() == TrainerGame::State::Menu, "back on the ride screen");

  // Ridden again, today's trail has the rider's best time to ride against.
  {
    auto today = [&](int frames) {
      pad.touch(MenuEvent::Choose, 0);
      pad.touch(MenuEvent::Act);
      pad.frame();
      pad.frame();
      game.countAsReal();
      for (int i = 0; i < frames; i++) pad.frame();
    };
    auto end = [&] {
      pad.press(Action::Back);
      pad.press(Action::Accept);
      const std::vector<std::string> bests = game.shown().bests;
      pad.press(Action::Accept);
      pad.frame();
      pad.frame();
      return bests;
    };
    today(2400);
    CHECK(game.ghost().empty(), "the first time, nothing to beat");
    end();
    game.profile().riderKg = 30;  // lighter: quicker up
    today(1200);
    CHECK(!game.ghost().empty(), "the second time, there is");
    writeUi(std::string(TEST_TMP) + "/game_ghost.png", 1920, 1080);
    for (int i = 0; i < 1500; i++) pad.frame();
    bool said = false;
    for (const std::string& b : end()) said = said || b.find("best time on this trail") != std::string::npos;
    CHECK(said, "the results say how it went against it");
  }

  // Who's riding: B from the ride screen, or Back on the handlebars.
  {
    CHECK(game.screen() == TrainerGame::Screen::Rides, "one rider: straight to the rides");
    writeUi(std::string(TEST_TMP) + "/game_menu_suggest.png", 1920, 1080);
    CHECK(pad.bar.back, "the bridge's cards go back");
    pad.touch(MenuEvent::Back);
    pad.frame();
    CHECK(game.screen() == TrainerGame::Screen::Riders && pad.bar.title == "Who's riding?", "to who's riding: %s", pad.bar.title.c_str());
    pad.touch(MenuEvent::Choose, 3);  // (one rider, then Add, Change, Rides, Sound)
    pad.frame();
    CHECK(game.screen() == TrainerGame::Screen::History && pad.bar.items.size() == 3, "their rides: %zu pages", pad.bar.items.size());
    for (int i = 0; i < 3; i++) {
      pad.touch(MenuEvent::Choose, i);
      writeUi(std::string(TEST_TMP) + "/game_history_" + std::to_string(i) + ".png", 1920, 1080);
    }
    pad.press(Action::Back);
    pad.frame();
    CHECK(game.screen() == TrainerGame::Screen::Riders, "B: back to the riders");
    // A young rider, added on the handlebars: age 9.
    pad.touch(MenuEvent::Choose, 1);
    CHECK(pad.bar.title == "New rider", "add: %s", pad.bar.title.c_str());
    pad.touch(MenuEvent::Choose, 1);
    for (int i = 0; i < 9; i++) pad.touch(MenuEvent::More);
    pad.touch(MenuEvent::Act);
    pad.touch(MenuEvent::Choose, 8);  // Comes along
    pad.touch(MenuEvent::More);
    pad.touch(MenuEvent::Act);
    pad.touch(MenuEvent::Choose, 9);  // Save
    CHECK(game.profiles().list.size() == 2 && game.profile().young() && game.profile().ftp == 100, "a rider of 9, from an FTP of 100");
    CHECK(!game.profile().id.empty(), "saved");
    pad.touch(MenuEvent::Choose, 1);
    pad.frame();
    CHECK(game.screen() == TrainerGame::Screen::Rides && pad.bar.items.size() == 4 && pad.bar.selected == 0,
          "picked: their own ride screen, on today's trail (%zu, %d)", pad.bar.items.size(), pad.bar.selected);
    writeUi(std::string(TEST_TMP) + "/game_menu_young.png", 1920, 1080);
    pad.touch(MenuEvent::Choose, 0);
    pad.touch(MenuEvent::Act);
    pad.frame();
    pad.frame();
    CHECK(std::fabs(game.world().params().difficulty - 0.6f) < 0.01f, "the hills turned down: %.2f", game.world().params().difficulty);
    game.countAsReal();
    game.world().trainer().target = 35;
    for (int i = 0; i < 2400; i++) pad.frame();
    CHECK(game.world().companion().kind() == CompanionKind::Dog && game.world().companion().lead() > 3, "the dog is in front: %.1f m",
          game.world().companion().lead());
    CHECK(game.world().ride().distance > 100, "35 W gets them along: %.0f m", game.world().ride().distance);
    writeUi(std::string(TEST_TMP) + "/game_ride_young.png", 1920, 1080);
    pad.press(Action::Back);
    pad.press(Action::Accept);
    CHECK(game.state() == TrainerGame::State::Results && game.shown().young && !game.shown().stickers.empty() && game.shown().load < 0,
          "their first ride earns a sticker (%zu)", game.shown().stickers.size());
    writeUi(std::string(TEST_TMP) + "/game_results_young.png", 1920, 1080);
  }

  // Started for one of the menu's pages, with nothing built behind it yet (the Xbox's --screen places), and for a
  // household, which starts at who's riding.
  {
    TrainerGame other;
    CHECK(other.init(Quality::Low, &err, false) && !other.world().hasStage(), "started without the backdrop: %s", err.c_str());
    CHECK(other.screen() == TrainerGame::Screen::Riders, "two riders: asks who it is");
    CHECK(other.openPage("places") && other.world().hasStage(), "a page of the menu has the ride behind it");
    Pad p2;
    p2.g = &other;
    for (int i = 0; i < 5; i++) p2.frame();
    CHECK(p2.bar.title == "Where to ride?", "--screen places: %s", p2.bar.title.c_str());
    other.openPage("routes");
    p2.frame();
    CHECK(p2.bar.title == "Which route?", "--screen routes: %s", p2.bar.title.c_str());
  }

  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

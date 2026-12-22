// BridgeCentral against tools/fakebridge.py, over real sockets: FtmsTrainer
// rides through it, taps arrive, the bridge's screen gets the gear, the
// trainer drops and comes back, the bridge restarts, the last will runs
// when the game vanishes, and a probe finds the bridge.
//
// Needs Python 3 (PYTHON and FAKEBRIDGE are set by CMake).
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

#include "bridge_central.h"
#include "draw2d.h"
#include "game.h"
#include "paths.h"
#include "ftms.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen_t = int;
#define popen _popen
#define pclose _pclose
#else
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) {                                                            \
      std::printf("%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c);    \
      failures++;                                                          \
    }                                                                      \
  } while (0)

static void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Waits up to `secs` for cond, checking every 20 ms.
static bool waitFor(double secs, const std::function<bool()>& cond) {
  auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(secs);
  while (std::chrono::steady_clock::now() < end) {
    if (cond()) return true;
    sleepMs(20);
  }
  return cond();
}

static std::string readFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

// A TCP port nobody is using (the OS's pick).
static int freePort() {
  int s = int(socket(AF_INET, SOCK_STREAM, 0));
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a);
  socklen_t len = sizeof a;
  getsockname(s, reinterpret_cast<sockaddr*>(&a), &len);
  int port = ntohs(a.sin_port);
#ifdef _WIN32
  closesocket(s);
#else
  close(s);
#endif
  return port;
}

// fakebridge.py as a child process: keys go to its stdin, its log to a file.
struct Fake {
  FILE* in = nullptr;
  std::string logPath;
  Fake(int port, bool discovery, const std::string& name) {
    logPath = std::string(TEST_TMP) + "/bridge_test_" + name + ".log";
    std::remove(logPath.c_str());
    std::string cmd = std::string("\"") + PYTHON + "\" -u \"" + FAKEBRIDGE + "\" --hz 10 --port " + std::to_string(port) +
                      (discovery ? "" : " --no-discovery") + " > \"" + logPath + "\" 2>&1";
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";  // cmd.exe /c strips the outer pair
#endif
    in = popen(cmd.c_str(), "w");
    if (!waitFor(10, [&] { return log().find("listening on") != std::string::npos; }))
      std::printf("fakebridge didn't start:\n%s\n", log().c_str());
  }
  ~Fake() { quit(); }
  void key(const std::string& k) {
    std::fputs((k + "\n").c_str(), in);
    std::fflush(in);
  }
  void quit() {
    if (!in) return;
    key("q");
    pclose(in);
    in = nullptr;
  }
  std::string log() const { return readFile(logPath); }
  bool saw(const std::string& s) const { return log().find(s) != std::string::npos; }
};

static void testRide() {
  int port = freePort();
  auto bridge = std::make_unique<Fake>(port, false, "ride");

  BridgeCentral::Options o;
  o.host = "127.0.0.1";
  o.port = port;
  o.discover = false;
  o.clientName = "bridge_test";
  auto central = std::make_unique<BridgeCentral>(o);
  BridgeCentral* bc = central.get();
  std::atomic<int> ups{0}, downs{0}, chose{-1}, choseMenu{-1}, side{0}, sideOf{-1};
  bc->onInput([&](const tl_input_event& e) {
    if (e.event == TL_MENU_CHOOSE) chose = e.value, choseMenu = e.menu_id;
    else if (e.event == TL_CHOICE_PICK) side = e.value, sideOf = e.menu_id;
    else (e.event == TL_SHIFT_UP ? ups : downs)++;
  });

  FtmsTrainer trainer(std::move(central), FtmsTrainer::Options{});
  trainer.start();
  using S = FtmsTrainer::State;

  // Connects, sets up and takes control.
  CHECK(waitFor(10, [&] { return trainer.state() == S::Ready; }));
  CHECK(bc->status().link == BridgeCentral::Link::Up);
  CHECK(bc->status().bridgeName == "Fake bridge");
  CHECK(bc->status().trainerName == "Fake Hub");
  CHECK(bc->status().trainerAddress == "FA:CE:00:00:00:01");
  CHECK(trainer.name() == "Fake Hub");
  CHECK(bridge->saw("hello from 'bridge_test', protocol 1."));  // any minor version

  // Power, cadence and heart rate come through.
  CHECK(waitFor(5, [&] { return trainer.power() > 50 && trainer.cadence() > 0 && trainer.heartRate() > 0; }));

  // A grade: the fake rider pushes harder uphill.
  trainer.setGrade(8);
  CHECK(waitFor(8, [&] { return trainer.power() > 180; }));

  // Taps on the bridge.
  bridge->key("u");
  bridge->key("u");
  bridge->key("d");
  CHECK(waitFor(3, [&] { return ups == 2 && downs == 1; }));

  // The bridge's screen.
  tl_display d{};
  d.screen = TL_SCREEN_RIDING;
  d.gear = 7;
  d.gear_count = 12;
  d.grade_tenths = 80;
  d.elapsed_s = 61;
  d.distance_m = 1234;
  bc->setDisplay(d);
  CHECK(waitFor(3, [&] { return bridge->saw("display: riding, gear 7/12, grade 8.0%"); }));

  // The bridge's menu (1.1): held back while riding, then sent after the
  // DISPLAY that says paused, and a tap on it comes back with its id.
  tl_menu m{};
  m.id = 9;
  m.layout = TL_MENU_LIST;
  m.selected = TL_MENU_NO_SELECTION;
  m.count = 2;
  std::strcpy(m.title, "Paused");
  std::strcpy(m.items[0].label, "Carry on");
  std::strcpy(m.items[1].label, "End the ride");
  bc->setMenu(m);
  sleepMs(600);
  CHECK(!bridge->saw("menu 9"));
  d.screen = TL_SCREEN_PAUSED;
  bc->setDisplay(d);
  CHECK(waitFor(3, [&] { return bridge->saw("menu 9 (list): 'Paused'"); }));
  {
    const std::string l = bridge->log();
    CHECK(l.find("display: paused") < l.find("menu 9"));
  }
  bridge->key("c 1");
  CHECK(waitFor(3, [&] { return chose == 1 && choseMenu == 9; }));

  // A choice of ways (1.3): held back until the DISPLAY that says riding,
  // a touch comes back with its id, it's sent again after a pause, and it goes.
  auto count = [&](const std::string& what) {
    const std::string l = bridge->log();
    int n = 0;
    for (size_t at = l.find(what); at != std::string::npos; at = l.find(what, at + 1)) n++;
    return n;
  };
  tl_choice c{};
  bc->setChoice(c);  // none yet: nothing sent
  c.id = 5;
  c.flags = TL_CHOICE_OPEN;
  c.current = TL_SIDE_RIGHT;
  std::strcpy(c.title, "Log pile ahead");
  std::strcpy(c.left, "Easier way");
  std::strcpy(c.right, "Main line");
  bc->setChoice(c);
  sleepMs(600);
  CHECK(count("choice") == 0);
  d.screen = TL_SCREEN_RIDING;
  bc->setDisplay(d);
  CHECK(waitFor(3, [&] { return bridge->saw("choice 5: 'Log pile ahead', left 'Easier way', right 'Main line', going right"); }));
  bridge->key("left");
  CHECK(waitFor(3, [&] { return side == TL_SIDE_LEFT && sideOf == 5; }));
  c.current = TL_SIDE_LEFT;
  bc->setChoice(c);
  CHECK(waitFor(3, [&] { return bridge->saw("going left"); }));
  d.screen = TL_SCREEN_PAUSED;
  bc->setDisplay(d);
  CHECK(waitFor(3, [&] { return count("display: paused") == 2; }));
  d.screen = TL_SCREEN_RIDING;
  bc->setDisplay(d);
  CHECK(waitFor(3, [&] { return count("going left") == 2; }));
  bc->setChoice(tl_choice{});
  CHECK(waitFor(3, [&] { return bridge->saw("choice 5 gone"); }));

  // The trainer sleeps and wakes: FtmsTrainer sees it go and comes back.
  bridge->key("drop");
  CHECK(waitFor(3, [&] { return trainer.state() != S::Ready; }));
  CHECK(waitFor(15, [&] { return trainer.state() == S::Ready; }));
  CHECK(waitFor(5, [&] { return trainer.power() > 50; }));

  // The bridge restarts (power cut, new firmware): the link comes back by itself.
  int before = bc->status().connections;
  bridge.reset();
  CHECK(waitFor(6, [&] { return bc->status().link != BridgeCentral::Link::Up; }));
  bridge = std::make_unique<Fake>(port, false, "ride2");
  CHECK(waitFor(15, [&] { return trainer.state() == S::Ready; }));
  CHECK(bc->status().connections > before);
  // The screen is sent again on the new connection.
  CHECK(waitFor(3, [&] { return bridge->saw("display: riding, gear 7/12"); }));

  // The last will: reset the trainer if the game vanishes.
  bc->setLastWill(ftms::kControl, {ftms::Reset});
  sleepMs(500);
  // Vanish: stop the central with the will still set.
  bc->stop();
  CHECK(waitFor(6, [&] { return bridge->saw("carrying out last will: write 01 to handle 2"); }));
}

static void testDiscovery() {
  int port = freePort();
  Fake bridge(port, true, "probe");
  BridgeCentral::Options o;
  o.probeAddress = "127.0.0.1";  // a broadcast may not reach a test box's loopback
  BridgeCentral bc(o);
  std::string err;
  CHECK(bc.start(&err));
  CHECK(waitFor(8, [&] { return bc.status().link == BridgeCentral::Link::Up; }));
  CHECK(bc.status().host == "127.0.0.1");
  bc.stop();
}

// A saved address that is wrong costs a moment, then the probe finds it.
static void testSavedThenProbe() {
  int port = freePort();
  Fake bridge(port, true, "saved");
  BridgeCentral::Options o;
  o.savedHost = "192.0.2.1";  // TEST-NET-1: nothing answers there
  o.probeAddress = "127.0.0.1";
  o.connectTimeout = 1;
  BridgeCentral bc(o);
  std::string err;
  CHECK(bc.start(&err));
  CHECK(waitFor(10, [&] { return bc.status().link == BridgeCentral::Link::Up; }));
  bc.stop();
}

// The game riding the trainer through the bridge: it takes over from the
// fake trainer once the real one is live, sends it the road (the fake
// rider then pushes harder uphill), and in ERG the trainer holds the
// workout's target.
static void testGame() {
  setDataRoot(TRAINER_ROOT);
  const std::string dir = std::string(TEST_TMP) + "/bridge_test_save";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  setSaveRoot(dir);

  int port = freePort();
  Fake bridge(port, false, "game");
  BridgeCentral::Options o;
  o.host = "127.0.0.1";
  o.port = port;
  o.discover = false;
  auto central = std::make_unique<BridgeCentral>(o);
  FtmsTrainer hub(std::move(central), FtmsTrainer::Options{});
  hub.start();

  TrainerGame game;
  std::string err;
  CHECK(game.init(Quality::Low, &err));
  game.setTrainer(&hub);
  Input in;
  auto t0 = std::chrono::steady_clock::now();
  auto frames = [&](double seconds) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
    // As long as asked, and at least that much ride time (dt is 1/30 s a frame).
    for (int n = 0; std::chrono::steady_clock::now() < until || n < int(seconds * 30); n++) {
      in.update(Input::Held{}, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      game.update(in, 1.0f / 30);
      ui2d::begin(640, 360, 1.0f / 30);
      game.drawUi();
      sleepMs(33);
    }
  };
  CHECK(waitFor(10, [&] { frames(0.1); return game.powerSource() == PowerSource::Trainer; }));

  // A ride on hills: the trainer's power is the rider's.
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 5;
  // Building the ride takes a while on a slow machine: ride once it's built.
  auto ridden = [&] { frames(0.1); return game.state() == TrainerGame::State::Riding; };
  game.startRide(spec, 1);
  CHECK(waitFor(60, ridden));
  frames(4);
  CHECK(game.world().ride().distance > 5);
  CHECK(std::fabs(game.world().ride().power - hub.power()) < 40);

  // ERG: the trainer holds the target the HUD shows.
  const bool shortRide = game.world().ride().distance < 50;  // ends at once; else asks
  in.tap(Action::Back);
  frames(0.2);
  if (!shortRide) in.tap(Action::Accept), frames(0.2);
  CHECK(game.state() == TrainerGame::State::Menu);
  spec = defaultSpec(Mode::Endurance);
  spec.control = 1;
  spec.warmMin = 0;
  game.startRide(spec, 11);
  CHECK(waitFor(60, ridden));
  // The trainer's reported power settles onto the new target over a few
  // seconds (it comes down from the free ride's): give it up to 10.
  frames(4);
  const int target = game.display().targetWatts;
  CHECK(game.display().mode == 1 && target > 0);
  for (int k = 0; k < 6 && std::fabs(hub.power() - float(target)) >= 6; k++) frames(1);
  CHECK(std::fabs(hub.power() - float(target)) < 6);
  std::printf("ERG: target %d W, trainer %.0f W\n", target, hub.power());
}

int main() {
#ifdef _WIN32
  WSADATA wsa;
  WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
  testRide();
  testGame();
  testDiscovery();
  testSavedThenProbe();
  if (failures) std::printf("%d check(s) failed\n", failures);
  else std::printf("bridge: all passed\n");
  return failures ? 1 : 0;
}

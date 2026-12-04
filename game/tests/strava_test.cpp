// Strava against a stand-in for Strava (an http.h transport in this
// process): the sign-in address, the answer from the bridge and the token
// swap, the upload queue (on Strava, refused, offline), and the game's
// Strava screen driven from the gamepad and the bridge's forms.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

#include <nlohmann/json.hpp>

#include "draw2d.h"
#include "game.h"
#include "http.h"
#include "paths.h"
#include "raster2d.h"
#include "ride_keep.h"
#include "strava.h"
#include "strava_connect.h"
#include "strava_queue.h"

namespace fs = std::filesystem;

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

// The stand-in Strava.
struct FakeStrava {
  std::mutex m;
  bool offline = false;
  std::string refuseUploadWith;  // an error for the next upload, if set
  int uploads = 0, refreshes = 0;
  std::string lastUploadBody, lastUploadType, lastAuth;
  long tokenSerial = 0;

  HttpResponse operator()(const HttpRequest& r) {
    std::lock_guard<std::mutex> l(m);
    HttpResponse a;
    if (offline) return a.error = "offline", a;
    auto header = [&](const char* k) {
      for (auto& [hk, hv] : r.headers)
        if (hk == k) return hv;
      return std::string();
    };
    if (r.url == "https://www.strava.com/oauth/token" && r.method == "POST") {
      const long exp = long(std::time(nullptr)) + 6 * 3600;
      auto fresh = [&] {
        ++tokenSerial;
        return nlohmann::json{{"access_token", "a" + std::to_string(tokenSerial)},
                              {"refresh_token", "r" + std::to_string(tokenSerial)},
                              {"expires_at", exp}};
      };
      if (r.body.find("grant_type=authorization_code") != std::string::npos) {
        if (r.body.find("code=good") == std::string::npos || r.body.find("client_secret=s3cret") == std::string::npos)
          return a.status = 400, a.body = R"({"message":"Bad Request"})", a;
        nlohmann::json tokens = fresh();
        tokens["athlete"] = {{"firstname", "Andy"}, {"lastname", "M"}};
        return a.status = 200, a.body = tokens.dump(), a;
      }
      if (r.body.find("grant_type=refresh_token") != std::string::npos) {
        refreshes++;
        if (r.body.find("refresh_token=dead") != std::string::npos) return a.status = 400, a.body = "{}", a;
        return a.status = 200, a.body = fresh().dump(), a;
      }
      return a.status = 400, a;
    }
    if (r.url == "https://www.strava.com/api/v3/uploads" && r.method == "POST") {
      uploads++;
      lastAuth = header("Authorization");
      lastUploadType = header("Content-Type");
      lastUploadBody = r.body;
      if (!refuseUploadWith.empty()) {
        std::string e = refuseUploadWith;
        refuseUploadWith.clear();
        return a.status = 201, a.body = nlohmann::json({{"id", 8}, {"error", e}}).dump(), a;
      }
      return a.status = 201, a.body = R"({"id":7,"status":"Your activity is still being processed."})", a;
    }
    if (r.url == "https://www.strava.com/api/v3/uploads/7" && r.method == "GET")
      return a.status = 200, a.body = R"({"id":7,"activity_id":99})", a;
    return a.status = 404, a;
  }
};

FakeStrava* g_fake = nullptr;

// The state in a sign-in address.
std::string stateOf(const std::string& url) {
  auto at = url.find("state=");
  return at == std::string::npos ? "" : url.substr(at + 6);
}

template <class F>
bool waitFor(F f, double secs = 5) {
  auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(secs);
  while (std::chrono::steady_clock::now() < end) {
    if (f()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return f();
}

void writeFile(const std::string& path, const std::string& bytes) {
  fs::create_directories(fs::path(path).parent_path());
  std::ofstream(path, std::ios::binary) << bytes;
}

}  // namespace

int main() {
  setDataRoot(TRAINER_ROOT);
  std::string dir = std::string(TEST_TMP) + "/strava_test_save";
  fs::remove_all(dir);
  fs::create_directories(dir);
  setSaveRoot(dir);

  // With no transport, nothing is sent and it says so.
  CHECK(httpSend(HttpRequest{}).status == 0 && !httpSend(HttpRequest{}).error.empty(), "no transport: no answer");

  FakeStrava fake;
  g_fake = &fake;
  setHttp([](const HttpRequest& r) { return (*g_fake)(r); });

  // ---- the pieces
  CHECK(percentEncode("a b&c=d/é") == "a%20b%26c%3Dd%2F%C3%A9", "percent: %s", percentEncode("a b&c=d/é").c_str());
  CHECK(formEncode({{"a", "1"}, {"b", "x y"}}) == "a=1&b=x%20y", "form");
  std::string type;
  std::string body = multipartBody({{"data_type", "fit"}}, {"file", "r.fit", "application/octet-stream", "\x0e\x10" "FIT"}, type);
  const std::string boundary = type.substr(type.find("boundary=") + 9);
  CHECK(type.rfind("multipart/form-data; boundary=", 0) == 0, "multipart type %s", type.c_str());
  CHECK(body.find("--" + boundary + "\r\nContent-Disposition: form-data; name=\"data_type\"\r\n\r\nfit\r\n") == 0 &&
            body.find("filename=\"r.fit\"") != std::string::npos && body.find("\x0e\x10" "FIT\r\n--" + boundary + "--\r\n") != std::string::npos,
        "multipart body");

  AppConfig app;
  app.stravaClientId = "123";
  app.stravaClientSecret = "s3cret";
  const std::string state = stravaState("192.168.0.14");
  CHECK(state.rfind("192.168.0.14.", 0) == 0 && state.size() == 23, "state %s", state.c_str());
  CHECK(stravaState("192.168.0.14") != state, "a new nonce each time");
  const std::string url = stravaAuthorizeUrl(app, state);
  CHECK(url.find("https://www.strava.com/oauth/authorize?client_id=123&") == 0 &&
            url.find("redirect_uri=https%3A%2F%2Fandymantell.github.io%2Fcycle-trainer-xbox%2Fstrava%2F") != std::string::npos &&
            url.find("scope=activity:write,read") != std::string::npos && stateOf(url) == state,
        "sign-in address %s", url.c_str());

  // ---- a sign-in, answered through the bridge
  StravaConnect c;
  c.begin(app, "192.168.0.14", "p1");
  CHECK(c.step() == StravaConnect::Step::Waiting && !c.url().empty(), "waiting for the phone");
  const std::string st = stateOf(c.url());
  CHECK(!c.answer({"good", "192.168.0.14.notmine", "read,activity:write", ""}), "another sign-in's answer is ignored");
  CHECK(c.step() == StravaConnect::Step::Waiting, "still waiting");
  CHECK(c.answer({"good", st, "read", ""}), "the answer");
  CHECK(c.step() == StravaConnect::Step::Failed && c.message().find("permission to upload") != std::string::npos,
        "no upload permission: says so (%s)", c.message().c_str());
  c.begin(app, "192.168.0.14", "p1");
  CHECK(c.answer({"", stateOf(c.url()), "", "access_denied"}) && c.step() == StravaConnect::Step::Failed, "declined");
  c.begin(app, "192.168.0.14", "p1");
  CHECK(c.answer({"bad", stateOf(c.url()), "read,activity:write", ""}), "a bad code");
  StravaLink link;
  std::string pid;
  CHECK(waitFor([&] { return c.poll(&link, &pid) || c.step() == StravaConnect::Step::Failed; }) &&
            c.step() == StravaConnect::Step::Failed && c.message().find("400") != std::string::npos,
        "Strava turns it down: %s", c.message().c_str());
  c.begin(app, "192.168.0.14", "p1");
  const std::string goodState = stateOf(c.url());
  CHECK(c.answer({"good", goodState, "read,activity:write", ""}) && c.step() == StravaConnect::Step::Exchanging, "exchanging");
  CHECK(!c.answer({"good", goodState, "read,activity:write", ""}), "one answer per sign-in");
  bool got = waitFor([&] { return c.poll(&link, &pid); });
  CHECK(got && pid == "p1" && link.connected() && link.enabled && link.athlete == "Andy M" && link.accessToken == "a1",
        "connected: %s %s", pid.c_str(), link.athlete.c_str());

  // ---- the queue
  Profiles ps;
  ps.load();
  ps.app = app;
  Profile& p = ps.list[0];
  p.name = "Andy";
  ps.save();
  p.strava = link;
  ps.save();
  const std::string pend = pendingDir(ps, p);
  writeFile(pend + "/1000.fit", std::string("\x0e\x10\x00\x00ride one", 12));
  writeFile(pend + "/2000.fit", "ride two");
  StravaQueue q;
  q.pollSeconds = 0;
  q.poll(ps);
  CHECK(q.busy(), "the oldest goes");
  q.settle();
  q.poll(ps);
  CHECK(fs::exists(ps.ridesDir(p) + "/1000.fit") && !fs::exists(pend + "/1000.fit"), "on Strava: moved beside the rides");
  CHECK(fake.lastAuth == "Bearer a1" && fake.lastUploadBody.find("ride one") != std::string::npos &&
            fake.lastUploadBody.find("VirtualRide") != std::string::npos &&
            fake.lastUploadBody.find("cycle-trainer-" + p.id + "-1000") != std::string::npos,
        "the upload carries the file and its details");
  q.settle();
  q.poll(ps);  // the next one
  q.settle();
  q.poll(ps);
  CHECK(!fs::exists(pend + "/2000.fit") && q.status(p) == "On Strava", "both on Strava: %s", q.status(p).c_str());
  CHECK(fake.uploads == 2 && fake.refreshes == 0, "no refresh while the token is good (%d)", fake.refreshes);

  // Refused for good: out of the way.
  writeFile(pend + "/3000.fit", "ride three");
  fake.refuseUploadWith = "malformed file";
  q.nudge();
  q.poll(ps);
  q.settle();
  q.poll(ps);
  CHECK(fs::exists(pend + "/refused/3000.fit"), "refused: set aside (%s)", q.status(p).c_str());

  // Offline: stays, says it'll try again.
  writeFile(pend + "/4000.fit", "ride four");
  fake.offline = true;
  q.nudge();
  q.poll(ps);
  q.settle();
  q.poll(ps);
  CHECK(fs::exists(pend + "/4000.fit") && q.status(p).find("try again") != std::string::npos, "offline: %s",
        q.status(p).c_str());
  fake.offline = false;
  q.nudge();
  q.poll(ps);
  q.settle();
  q.poll(ps);
  CHECK(!fs::exists(pend + "/4000.fit"), "back online: sent");

  // ---- the game: the bridge's forms, the Strava screen
  fs::remove_all(dir);
  fs::create_directories(dir);
  TrainerGame game;
  std::string err;
  CHECK(game.init(Quality::Low, &err), "init: %s", err.c_str());
  Input in;
  double t = 0;
  GameMenu bar;
  auto frame = [&](std::initializer_list<Action> held = {}) {
    Input::Held h{};
    for (Action a : held) h[size_t(a)] = true;
    t += 1.0 / 30;
    in.update(h, t);
    game.update(in, 1.0f / 30);
    ui2d::begin(1920, 1080, 1.0f / 30);
    game.drawUi();
    bar = game.handlebarMenu();
    t += 0.001;
    in.update(Input::Held{}, t);
  };
  auto touch = [&](MenuEvent::Kind k, int v = 0) {
    in.menuTap({k, v, bar.id});
    frame();
  };
  frame();
  CHECK(bar.layout == GameMenu::Cards && bar.items.back().label == "Strava", "the bridge's cards end with Strava");
  touch(MenuEvent::Choose, int(bar.items.size()) - 1);
  CHECK(game.state() == TrainerGame::State::Strava, "the Strava card opens the Strava screen");
  CHECK(bar.layout == GameMenu::Summary && bar.title == "Strava setup", "no API app yet: setup (%s)", bar.title.c_str());
  game.setBridgeAddress("192.168.0.14");
  frame();
  CHECK(bar.items.size() == 1 && bar.items[0].detail == "192.168.0.14/strava", "where to type it in: %s",
        bar.items.empty() ? "-" : bar.items[0].detail.c_str());
  writeUi(std::string(TEST_TMP) + "/strava_setup.png", 1920, 1080);

  game.bridgeForm(kFormStravaApp, {"123", "s3cret"});
  frame();
  CHECK(game.profiles().app.stravaReady(), "the bridge's setup page sets the app");
  {
    std::ifstream cfg(dir + "/config.json");
    nlohmann::json j = nlohmann::json::parse(cfg, nullptr, false);
    CHECK(!j.is_discarded() && j.value("strava_client_secret", "") == "s3cret", "and it's saved");
  }
  CHECK(bar.layout == GameMenu::List && bar.items.size() == 1 && bar.items[0].label == "Connect Strava",
        "then Connect (%s)", bar.title.c_str());
  writeUi(std::string(TEST_TMP) + "/strava_connect.png", 1920, 1080);
  frame({Action::Accept});
  CHECK(game.stravaConnect().step() == StravaConnect::Step::Waiting && bar.layout == GameMenu::None &&
            bar.title == "Scan the code on the TV",
        "A: the QR code");
  writeUi(std::string(TEST_TMP) + "/strava_qr.png", 1920, 1080);
  game.bridgeForm(kFormStravaSignIn, {"good", stateOf(game.stravaConnect().url()), "read,activity:write", ""});
  bool connected = waitFor([&] {
    frame();
    return game.profiles().list[size_t(game.profiles().last)].strava.connected();
  });
  const Profile& me = game.profiles().list[size_t(game.profiles().last)];
  CHECK(connected && me.strava.enabled && me.strava.athlete == "Andy M", "the phone's answer connects the profile");
  CHECK(bar.layout == GameMenu::List && bar.items.size() == 2 && bar.items[0].label == "Uploads" &&
            bar.items[0].detail == "On",
        "connected: uploads on (%zu)", bar.items.size());
  writeUi(std::string(TEST_TMP) + "/strava_connected.png", 1920, 1080);
  touch(MenuEvent::Choose, 0);
  CHECK(!me.strava.enabled && bar.items[0].detail == "Off", "uploads off from the handlebars");
  frame({Action::Accept});
  CHECK(me.strava.enabled, "and on again from the pad");
  touch(MenuEvent::Back);
  CHECK(game.state() == TrainerGame::State::Menu && bar.layout == GameMenu::Cards, "Back: the rides");
  frame({Action::Camera});
  CHECK(game.state() == TrainerGame::State::Strava, "Y opens it too");
  frame({Action::Down});
  frame({Action::Accept});
  CHECK(!me.strava.connected(), "Disconnect");
  frame({Action::Back});
  CHECK(game.state() == TrainerGame::State::Menu, "B: the rides");

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("all passed\n");
  setHttp(nullptr);
  return failures ? 1 : 0;
}

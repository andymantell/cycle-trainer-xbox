// Starting the game through the Xbox Device Portal: encoding, the CSRF
// cookie, finding the game in the package list, and the Launch button.
#include <string.h>

#include <string>
#include <vector>

#include "check.h"
#include "check_canvas.h"
#include "ui.h"
#include "xbox_portal.h"

using namespace bridge;

namespace {

std::string b64(const char* s) {
  char out[128];
  CHECK_EQ(base64((const uint8_t*)s, strlen(s), out, sizeof out), (strlen(s) + 2) / 3 * 4);
  return out;
}

TEST(base64_known_values) {
  // RFC 4648, section 10.
  CHECK(b64("") == "");
  CHECK(b64("f") == "Zg==");
  CHECK(b64("fo") == "Zm8=");
  CHECK(b64("foo") == "Zm9v");
  CHECK(b64("foob") == "Zm9vYg==");
  CHECK(b64("fooba") == "Zm9vYmE=");
  CHECK(b64("foobar") == "Zm9vYmFy");
  char tiny[4];
  CHECK_EQ(base64((const uint8_t*)"foo", 3, tiny, sizeof tiny), 0);  // needs 5 with the zero
}

TEST(url_encoding) {
  char out[64];
  CHECK(url_encode("a+b/c=d", out, sizeof out) > 0);
  CHECK(std::string(out) == "a%2Bb%2Fc%3Dd");  // '+' raw would arrive as a space
  CHECK(url_encode("Az09-_.~", out, sizeof out) > 0);
  CHECK(std::string(out) == "Az09-_.~");
  char tiny[3];
  CHECK_EQ(url_encode("+", tiny, sizeof tiny), 0);  // needs 4 with the zero
}

TEST(authorization_header) {
  char out[96];
  CHECK(basic_auth("Aladdin", "open sesame", out, sizeof out) > 0);
  CHECK(std::string(out) == "Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ==");  // RFC 7617
}

TEST(launch_request_path) {
  char out[512];
  CHECK(launch_path("CycleTrainerXbox_52ke94v50yejy!App",
                    "CycleTrainerXbox_1.0.0.0_x64__52ke94v50yejy", out, sizeof out) > 0);
  std::string p = out;
  std::string app = b64("CycleTrainerXbox_52ke94v50yejy!App");
  std::string pkg = b64("CycleTrainerXbox_1.0.0.0_x64__52ke94v50yejy");
  CHECK(p.rfind("/api/taskmanager/app?appid=", 0) == 0);
  CHECK(p.find("&package=") != std::string::npos);
  // Nothing but percent-encoded base64 in the query: no raw + / =.
  std::string query = p.substr(p.find('?') + 1);
  CHECK(query.find('+') == std::string::npos && query.find('/') == std::string::npos);
  char enc[256];
  url_encode(app.c_str(), enc, sizeof enc);
  CHECK(p.find(std::string("appid=") + enc + "&") != std::string::npos);
  url_encode(pkg.c_str(), enc, sizeof enc);
  CHECK(p.size() >= strlen(enc) && p.compare(p.size() - strlen(enc), strlen(enc), enc) == 0);
  char tiny[40];
  CHECK_EQ(launch_path("a!b", "c", tiny, sizeof tiny), 0);
}

TEST(csrf_cookie) {
  char t[64];
  CHECK(csrf_from_set_cookie("CSRF-Token=LTl/BWe4jrrz5rGJnISs27h6Sx/ZgHLw", t, sizeof t));
  CHECK(std::string(t) == "LTl/BWe4jrrz5rGJnISs27h6Sx/ZgHLw");
  CHECK(csrf_from_set_cookie(" CSRF-Token=abc; path=/; secure", t, sizeof t));
  CHECK(std::string(t) == "abc");
  CHECK(!csrf_from_set_cookie("Other=abc", t, sizeof t));
  CHECK(!csrf_from_set_cookie("CSRF-Token=", t, sizeof t));
  char tiny[3];
  CHECK(!csrf_from_set_cookie("CSRF-Token=abcdef", tiny, sizeof tiny));
}

// The shape of the portal's package list, with a nested Version object
// after the fields, another app before ours, and one after.
const char kPackages[] =
    "{\"InstalledPackages\" : [\n"
    "  {\"CanUninstall\" : false, \"Name\" : \"Other\", \"PackageFamilyName\" : \"Other_abc\",\n"
    "   \"PackageFullName\" : \"Other_1.0.0.0_x64__abc\", \"PackageOrigin\" : 4,\n"
    "   \"PackageRelativeId\" : \"Other_abc!App\", \"Publisher\" : \"CN=x\",\n"
    "   \"RegisteredUsers\" : [{\"UserDisplayName\" : \"Andy\", \"UserSID\" : \"S-1\"}],\n"
    "   \"Version\" : {\"Build\" : 0, \"Major\" : 1, \"Minor\" : 0, \"Revision\" : 0}},\n"
    "  {\"CanUninstall\" : true, \"Name\" : \"Cycle Trainer\", \"PackageFamilyName\" : "
    "\"CycleTrainerXbox_52ke94v50yejy\",\n"
    "   \"PackageFullName\" : \"CycleTrainerXbox_1.0.7.0_x64__52ke94v50yejy\", \"PackageOrigin\" : 3,\n"
    "   \"PackageRelativeId\" : \"CycleTrainerXbox_52ke94v50yejy!App\", \"Publisher\" : \"CN=\\\"Andy\\\"\",\n"
    "   \"Version\" : {\"Build\" : 7, \"Major\" : 1, \"Minor\" : 0, \"Revision\" : 0}},\n"
    "  {\"Name\" : \"CycleTrainerXboxBeta\", \"PackageFullName\" : \"CycleTrainerXboxBeta_1.0.0.0_x64__zzz\",\n"
    "   \"PackageRelativeId\" : \"CycleTrainerXboxBeta_zzz!App\"}\n"
    "]}";

TEST(finds_the_game_whole) {
  PackageFinder f("CycleTrainerXbox_52ke94v50yejy");
  f.feed(kPackages, strlen(kPackages));
  CHECK(f.found());
  CHECK(std::string(f.full_name()) == "CycleTrainerXbox_1.0.7.0_x64__52ke94v50yejy");
  CHECK(std::string(f.aumid()) == "CycleTrainerXbox_52ke94v50yejy!App");
}

TEST(finds_the_game_in_pieces) {
  // Whatever way the body is cut up as it arrives.
  for (size_t step = 1; step < 40; step += 3) {
    PackageFinder f("CycleTrainerXbox_52ke94v50yejy");
    size_t n = strlen(kPackages);
    for (size_t i = 0; i < n; i += step) f.feed(kPackages + i, i + step > n ? n - i : step);
    CHECK(f.found());
    CHECK(std::string(f.full_name()) == "CycleTrainerXbox_1.0.7.0_x64__52ke94v50yejy");
  }
}

TEST(game_not_installed) {
  PackageFinder f("CycleTrainerXbox_nothere");
  f.feed(kPackages, strlen(kPackages));
  CHECK(!f.found());
  PackageFinder g("CycleTrainerXbox_52ke94v50yejy");
  g.feed("{\"InstalledPackages\" : []}", 25);
  CHECK(!g.found());
}

TEST(smartglass_packets) {
  uint8_t out[96];
  // Discovery: 0xDD00, payload 10 bytes, version 0; flags 0, client type 3, versions 0 to 2.
  const uint8_t disco[] = {0xDD, 0x00, 0, 10, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 2};
  CHECK_EQ(smartglass_discovery(out, sizeof out), sizeof disco);
  CHECK(memcmp(out, disco, sizeof disco) == 0);
  // Power on: 0xDD02, payload 19 bytes; the Live ID as a SmartGlass string.
  size_t n = smartglass_power_on("FD00AE44DA7E0E91", out, sizeof out);
  CHECK_EQ(n, 6 + 2 + 16 + 1);
  const uint8_t head[] = {0xDD, 0x02, 0, 19, 0, 0, 0, 16};
  CHECK(memcmp(out, head, sizeof head) == 0);
  CHECK(memcmp(out + 8, "FD00AE44DA7E0E91", 16) == 0);
  CHECK_EQ(out[24], 0);
  CHECK_EQ(smartglass_power_on("", out, sizeof out), 0);
  CHECK_EQ(smartglass_power_on("FD00AE44DA7E0E91", out, 20), 0);
}

TEST(smartglass_live_id_from_reply) {
  // A discovery reply: header, flags, type, name, uuid, error, then the DER
  // certificate, with the Live ID as its subject's common name.
  std::vector<uint8_t> r = {0xDD, 0x01, 0, 0, 0, 0,   // header
                            0, 0, 0, 2, 0, 1,     // flags, client type
                            0, 7, 'X', 'B', 'O', 'X', 'O', 'N', 'E', 0,  // name
                            0, 4, 'a', 'b', 'c', 'd', 0,                 // uuid
                            0, 0, 0, 0};                                 // last error
  std::vector<uint8_t> cert = {0x30, 0x82, 0x01, 0x00, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x10};
  for (const char* p = "FD00AE44DA7E0E91"; *p; p++) cert.push_back((uint8_t)*p);
  cert.push_back(0x30);
  cert.push_back(0x00);
  r.push_back(0);
  r.push_back((uint8_t)cert.size());
  r.insert(r.end(), cert.begin(), cert.end());
  char id[20];
  CHECK(smartglass_live_id(r.data(), r.size(), id, sizeof id));
  CHECK(std::string(id) == "FD00AE44DA7E0E91");
  std::vector<uint8_t> other = r;
  other[1] = 0x02;  // not a discovery reply
  CHECK(!smartglass_live_id(other.data(), other.size(), id, sizeof id));
  CHECK(!smartglass_live_id(r.data(), r.size() - 18, id, sizeof id));  // cut before the ID ends
}

TEST(status_codes) {
  CHECK(launch_error_for_status(200) == LaunchError::None);
  CHECK(launch_error_for_status(204) == LaunchError::None);
  CHECK(launch_error_for_status(401) == LaunchError::BadLogin);
  CHECK(launch_error_for_status(403) == LaunchError::BadLogin);
  CHECK(launch_error_for_status(0) == LaunchError::NoConsole);
  CHECK(launch_error_for_status(-1) == LaunchError::NoConsole);
  CHECK(launch_error_for_status(500) == LaunchError::Refused);
  CHECK(launch_error_for_status(404) == LaunchError::Refused);
}

TEST(launcher_states) {
  Launcher l;
  CHECK(l.state(0) == Launcher::State::Idle);
  CHECK(l.press(100));
  CHECK(l.state(150) == Launcher::State::Starting);
  CHECK(!l.press(200));  // one request at a time
  l.finished(LaunchError::None, 2000);
  CHECK(l.state(2000) == Launcher::State::Started);
  CHECK(!l.press(3000));  // the game is on its way: no second launch
  CHECK(l.state(2000 + Launcher::kStartedMs) == Launcher::State::Idle);
  CHECK(l.press(40000));
  l.finished(LaunchError::NoConsole, 41000);
  CHECK(l.state(41000) == Launcher::State::Failed);
  CHECK(l.error() == LaunchError::NoConsole);
  CHECK(l.press(42000));  // a failure can be retried straight away
  l.finished(LaunchError::BadLogin, 43000);
  CHECK(l.state(43000 + Launcher::kFailedMs) == Launcher::State::Idle);
  l.finished(LaunchError::None, 60000);  // a stray answer with no request out
  CHECK(l.state(60000) == Launcher::State::Idle);
}

View status_view(LaunchShow launch) {
  View v;
  v.wifi = true;
  v.ssid = "home";
  v.ip = "192.168.0.14";
  v.trainer.state = TL_SCANNING;
  v.launch = launch;
  return v;
}

Gesture of(Gesture::Kind k) {
  Gesture g;
  g.kind = k;
  return g;
}

Gesture tap(Rect r) {
  Gesture g;
  g.kind = Gesture::Tap;
  g.x = (int16_t)(r.x + r.w / 2);
  g.y = (int16_t)(r.y + r.h / 2);
  return g;
}

TEST(launch_screen) {
  Ui ui;
  View v = status_view(LaunchShow::Ready);
  CHECK(ui.screen(v) == Ui::Screen::Launch);
  // A tap anywhere launches: the middle, a corner, the status lines at the bottom.
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 1) == Action::LaunchGame);
  CHECK(ui.handle(tap(Rect{5, 5, 1, 1}), v, 1) == Action::LaunchGame);
  CHECK(ui.handle(tap(Rect{300, 230, 1, 1}), v, 1) == Action::LaunchGame);
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 1) == Action::LaunchGame);
  Gesture swipe;
  swipe.kind = Gesture::SwipeUp;
  CHECK(ui.handle(swipe, v, 1) == Action::None);  // only a tap
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(has_text(c, "Launch game"));
  CHECK(has_text(c, "Wi-Fi home  192.168.0.14"));

  v.launch = LaunchShow::Starting;  // already asking: a second tap does nothing
  v.launch_step = "Waking the Xbox";
  CheckCanvas w;
  ui.draw(w, v, 2);
  CHECK(has_text(w, "Waking the Xbox"));
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 2) == Action::None);
  v.launch = LaunchShow::Started;
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 2) == Action::None);
  v.launch = LaunchShow::Failed;
  v.launch_error = launch_error_text(LaunchError::NoConsole);
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 3) == Action::LaunchGame);
  CheckCanvas d;
  ui.draw(d, v, 3);
  CHECK(has_text(d, "No Xbox found"));
  CHECK(has_text(d, "Tap to try again"));

  // A long press still opens Settings.
  CHECK(ui.handle(of(Gesture::LongPress), v, 4) == Action::None);
  CHECK(ui.screen(v) == Ui::Screen::Settings);
}

TEST(launch_screen_goes_with_the_game) {
  Ui ui;
  View v = status_view(LaunchShow::Ready);
  v.trainer.state = TL_READY;  // even with the trainer ready: nothing to ride until the game is here
  CHECK(ui.screen(v) == Ui::Screen::Launch);
  v.game = true;
  v.has_display = true;  // and has said what to show
  v.display.screen = TL_SCREEN_RIDING;
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  CHECK(ui.handle(tap(Ui::kPause), v, 2) == Action::Pause);
  v.trainer.state = TL_SCANNING;
  CHECK(ui.screen(v) == Ui::Screen::Status);

  v = status_view(LaunchShow::Hidden);  // not set up: Status as before
  CHECK(ui.screen(v) == Ui::Screen::Status);
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 5) == Action::None);
  CheckCanvas f;
  ui.draw(f, v, 5);
  CHECK(has_text(f, "Hold anywhere for settings"));
}

TEST(loading_screen) {
  Ui ui;
  View v = status_view(LaunchShow::Started);  // launched: Loading until the game is here
  v.trainer.state = TL_READY;
  CHECK(ui.screen(v) == Ui::Screen::Loading);
  CHECK(ui.handle(tap(Rect{160, 120, 1, 1}), v, 1) == Action::None);
  CheckCanvas c;
  ui.draw(c, v, 1);
  CHECK(has_text(c, "Loading..."));
  CHECK(!has_text(c, "watts, 3 s"));

  v.game = true;  // it said hello but has sent nothing to show: still loading, no numbers
  v.launch = LaunchShow::Ready;
  v.has_power = true;
  v.power = 150;
  CHECK(ui.screen(v) == Ui::Screen::Loading);
  CheckCanvas d;
  ui.draw(d, v, 2);
  CHECK(has_text(d, "Loading..."));
  CHECK(!has_text(d, "150"));
  CHECK(ui.handle(tap(Rect{160, 30, 1, 1}), v, 2) == Action::None);  // no shifting yet

  v.has_display = true;  // the game's first screen: the ride's numbers
  v.display.screen = TL_SCREEN_RIDING;
  CHECK(ui.screen(v) == Ui::Screen::Ride);
  v.has_display = false;
  tl_menu m{};
  v.has_menu = true;
  v.menu = &m;
  CHECK(ui.screen(v) == Ui::Screen::Menu);

  v = status_view(LaunchShow::Started);  // a long press still opens Settings
  ui.handle(of(Gesture::LongPress), v, 3);
  CHECK(ui.screen(v) == Ui::Screen::Settings);
}

TEST(xbox_off_in_settings) {
  Ui ui;
  View v = status_view(LaunchShow::Ready);
  ui.handle(of(Gesture::LongPress), v, 1);
  CHECK(ui.screen(v) == Ui::Screen::Settings);
  Rect row = Ui::settings_row(Ui::kRowXbox);
  CheckCanvas a;
  ui.draw(a, v, 2);
  CHECK(has_text(a, "Turn off Xbox"));
  CHECK(ui.handle(tap(row), v, 3) == Action::None);  // the first tap asks
  CheckCanvas b;
  ui.draw(b, v, 4);
  CHECK(has_text(b, "Tap again: Xbox off"));
  CHECK(ui.handle(tap(row), v, 5) == Action::XboxOff);
  v.xbox_note = "Xbox turning off";  // how it went, for a few seconds
  CheckCanvas c;
  ui.draw(c, v, 6);
  CHECK(has_text(c, "Xbox turning off"));
  for (auto& p : c.problems) printf("      %s\n", p.c_str());
  CHECK(c.problems.empty());
  CHECK(ui.handle(tap(row), v, 7) == Action::None);  // asks again next time
  CHECK(ui.handle(tap(Ui::settings_row(Ui::kRowBrightness)), v, 8) == Action::Brightness);
  CHECK(ui.handle(tap(row), v, 9) == Action::None);  // something between: asks again

  v = status_view(LaunchShow::Hidden);  // no Device Portal details: the row is the Wi-Fi placeholder
  CHECK(ui.handle(tap(row), v, 10) == Action::None);
  CHECK(ui.handle(tap(row), v, 11) == Action::None);
  CheckCanvas d;
  ui.draw(d, v, 12);
  CHECK(has_text(d, "Wi-Fi setup (to come)"));
}

TEST(launch_layout_fits) {
  const LaunchShow shows[] = {LaunchShow::Ready, LaunchShow::Starting, LaunchShow::Started, LaunchShow::Failed};
  const LaunchError errors[] = {LaunchError::NotSetUp, LaunchError::NoAddress, LaunchError::NoConsole, LaunchError::NoWake, LaunchError::BadLogin,
                                LaunchError::NotInstalled, LaunchError::Refused};
  for (auto s : shows) {
    for (auto e : errors) {
      for (uint8_t trainer : {(uint8_t)TL_SCANNING, (uint8_t)TL_READY}) {
        Ui ui;
        View v = status_view(s);
        v.trainer.state = trainer;
        v.launch_error = launch_error_text(e);
        CheckCanvas c;
        ui.draw(c, v, 1);
        for (auto& p : c.problems) printf("      %s\n", p.c_str());
        CHECK(c.problems.empty());
      }
    }
  }
  // The button takes most of the screen, and leaves room for the status lines.
  CHECK(CheckCanvas::inside(Ui::kLaunchButton));
  CHECK(Ui::kLaunchButton.w >= 300 && Ui::kLaunchButton.h >= 180);
  CHECK(Ui::kLaunchButton.y + Ui::kLaunchButton.h <= 190);
}

}  // namespace

int main() {
  RUN(base64_known_values);
  RUN(url_encoding);
  RUN(authorization_header);
  RUN(launch_request_path);
  RUN(csrf_cookie);
  RUN(finds_the_game_whole);
  RUN(finds_the_game_in_pieces);
  RUN(game_not_installed);
  RUN(smartglass_packets);
  RUN(smartglass_live_id_from_reply);
  RUN(status_codes);
  RUN(launcher_states);
  RUN(launch_screen);
  RUN(launch_screen_goes_with_the_game);
  RUN(loading_screen);
  RUN(xbox_off_in_settings);
  RUN(launch_layout_fits);
  return report();
}

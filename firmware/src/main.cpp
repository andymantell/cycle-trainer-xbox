// The handlebar bridge: M5Stack CoreS3 SE between a Zwift Hub (Bluetooth
// LE) and the Xbox game (Trainer Link over Wi-Fi). See docs/PLAN.md,
// workstream B, and protocol/SPEC.md.
//
// UNTESTED ON HARDWARE: this file and ble_trainer.cpp were written before
// the board arrived. The logic they wire together (lib/bridge_core) is
// tested on a PC; see firmware/README.md.
#include <ESPmDNS.h>
#include <M5Unified.h>
#include <Preferences.h>
#include <WebServer.h>
#include <WiFi.h>
#include <WiFiUdp.h>

#include "ble_trainer.h"
#include "gfx_canvas.h"
#include "link_server.h"
#include "telemetry.h"
#include "ui.h"
#include "xbox_launch.h"
#include "web_pages.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#define WIFI_SSID ""
#define WIFI_PASSWORD ""
#define NO_SECRETS 1  // builds (for CI), but shows "No Wi-Fi set" until include/secrets.h exists
#endif
// The Launch button needs the Xbox's Device Portal details; a secrets.h
// from before them still builds, without the button.
#ifndef XBOX_PORTAL_USER
#define XBOX_PORTAL_USER ""
#endif
#ifndef XBOX_PORTAL_PASSWORD
#define XBOX_PORTAL_PASSWORD ""
#endif
#ifndef XBOX_HOST
#define XBOX_HOST ""
#endif
#ifndef XBOX_PACKAGE_FAMILY
#define XBOX_PACKAGE_FAMILY "CycleTrainerXbox_52ke94v50yejy"  // the game's: Identity Name in game/uwp/Package.appxmanifest, then the hash of its publisher
#endif

using namespace bridge;

namespace {

const char* kName = "Trainer bridge";
const char* kHostname = "trainer-bridge";
const Firmware kFirmware{0, 2, 0};
const uint8_t kBrightness[kBrightnessLevels] = {40, 90, 160, 255};  // UNVERIFIED: pick by eye on the board
const uint32_t kFrameMs = 100;

class ClientSink : public Sink {
 public:
  WiFiClient client;
  // For the serial log: frames sent by type, and writes the socket cut short.
  uint32_t notifies = 0, results = 0, result_errors = 0, others = 0, short_writes = 0;
  void send(const uint8_t* data, size_t n) override {
    if (n >= 4) {
      if (data[2] == TL_NOTIFY) notifies++;
      else if (data[2] == TL_RESULT) results++, result_errors += n > 4 && data[4] != TL_OK;
      else others++;
    }
    if (!client.connected()) return;
    size_t wrote = client.write(data, n);
    if (wrote != n) {
      short_writes++;
      Serial.printf("[link] short write %u of %u bytes (type 0x%02x): closing\n", (unsigned)wrote, (unsigned)n,
                    n >= 4 ? data[2] : 0);
      client.stop();
    }
  }
  void close() override { client.stop(); }
};

WiFiServer g_server(TL_TCP_PORT);
WiFiUDP g_udp;
WebServer g_web(80);  // web_pages.h: the rides page, for getting rides to Strava from a phone

// Ride files go in PSRAM where there is some (they can be a few hundred KB).
void* big_alloc(size_t n) {
  void* p = psramFound() ? ps_malloc(n) : nullptr;
  return p ? p : malloc(n);
}
RideStore g_rides(big_alloc, free);
RideStore g_perf(big_alloc, free);  // performance reports from the Xbox: each in its first file (web_pages.h, /perf)
ClientSink g_sink;
BleTrainer g_trainer;
LinkServer g_link(g_trainer, g_sink, kName, kFirmware);
Telemetry g_telemetry;
Ui g_ui;
GestureReader g_gestures;
XboxLauncher g_xbox;
Launcher g_launch;
const char* g_xbox_note = "";  // how turning the Xbox off went, shown in Settings
uint32_t g_xbox_note_at = 0;
uint32_t g_bridge_off_at = 0;  // once the Xbox has taken the shutdown: the bridge goes off too, then
const uint32_t kBridgeOffDelayMs = 3000;  // long enough to read "Xbox turning off"
Preferences g_prefs;
M5Canvas g_sprite(&M5.Display);
bool g_have_sprite = false;
bool g_net_up = false;
uint8_t g_brightness = 2;
uint32_t g_last_frame = 0;
char g_ip[16] = "";
uint8_t g_rx[1460];

// Every web request: web_pages.cpp decides, this only carries it.
void serve_web() {
  WebRequest req;
  req.post = g_web.method() == HTTP_POST;
  req.path = g_web.uri().c_str();
  for (int i = 0; i < g_web.args(); i++) {
    if (g_web.argName(i) == "plain") continue;  // the raw body, already parsed into fields
    req.params.emplace_back(g_web.argName(i).c_str(), g_web.arg(i).c_str());
  }
  WebReply r = answer(req, g_link, g_rides, g_perf);
  Serial.printf("[web] %s %s: %d\n", req.post ? "POST" : "GET", req.path.c_str(), r.status);
  g_web.sendHeader("Cache-Control", "no-store");
  if (r.data) {
    if (!r.filename.empty())
      g_web.sendHeader("Content-Disposition", String("attachment; filename=\"") + r.filename.c_str() + "\"");
    g_web.setContentLength(r.size);
    g_web.send(r.status, r.type.c_str(), "");
    g_web.sendContent(reinterpret_cast<const char*>(r.data), r.size);
    return;
  }
  g_web.send(r.status, r.type.c_str(), r.body.c_str());
}

// The Xbox sending a ride: POST /upload?id=<start>&kind=fit|jpg&size=<bytes>&title=...
// with the file as multipart form data, streamed into g_rides as it comes.
bool g_upload_ok = false;
void upload_part() {
  HTTPUpload& up = g_web.upload();
  switch (up.status) {
    case UPLOAD_FILE_START: {
      RideStore::Kind kind = g_web.arg("kind") == "jpg" ? RideStore::Picture : RideStore::Fit;
      g_upload_ok = g_rides.begin(g_web.arg("id").c_str(), kind, (size_t)g_web.arg("size").toInt(),
                                  g_web.arg("title").c_str());
      break;
    }
    case UPLOAD_FILE_WRITE:
      if (g_upload_ok) g_upload_ok = g_rides.append(up.buf, up.currentSize);
      break;
    case UPLOAD_FILE_END:
      if (g_upload_ok) g_upload_ok = g_rides.finish();
      break;
    default:  // aborted
      g_rides.abort();
      g_upload_ok = false;
      break;
  }
}
void upload_done() {
  WebReply r = upload_reply(g_upload_ok, g_upload_ok ? "" : g_rides.error());
  Serial.printf("[web] upload %s %s: %s\n", g_web.arg("id").c_str(), g_web.arg("kind").c_str(),
                g_upload_ok ? "kept" : g_rides.error().c_str());
  g_web.send(r.status, r.type.c_str(), r.body.c_str());
  g_upload_ok = false;
}

// The Xbox sending a performance report: POST /perf?id=<start>&size=<bytes>&title=...
// with the text as multipart form data, streamed into g_perf as it comes.
bool g_perf_ok = false;
void perf_part() {
  HTTPUpload& up = g_web.upload();
  switch (up.status) {
    case UPLOAD_FILE_START:
      g_perf_ok = g_perf.begin(g_web.arg("id").c_str(), RideStore::Fit, (size_t)g_web.arg("size").toInt(),
                               g_web.arg("title").c_str());
      break;
    case UPLOAD_FILE_WRITE:
      if (g_perf_ok) g_perf_ok = g_perf.append(up.buf, up.currentSize);
      break;
    case UPLOAD_FILE_END:
      if (g_perf_ok) g_perf_ok = g_perf.finish();
      break;
    default:  // aborted
      g_perf.abort();
      g_perf_ok = false;
      break;
  }
}
void perf_done() {
  WebReply r = upload_reply(g_perf_ok, g_perf_ok ? "" : g_perf.error());
  Serial.printf("[web] perf report %s (%s): %s\n", g_web.arg("id").c_str(), g_web.arg("title").c_str(),
                g_perf_ok ? "kept" : g_perf.error().c_str());
  g_web.send(r.status, r.type.c_str(), r.body.c_str());
  g_perf_ok = false;
}

void start_network_services() {
  g_server.begin();
  g_server.setNoDelay(true);
  g_udp.begin(TL_UDP_PORT);
  static bool web_started = false;  // once: it keeps listening across Wi-Fi drops
  if (!web_started) {
    g_web.on("/upload", HTTP_POST, upload_done, upload_part);  // the Xbox sending a ride
    g_web.on("/perf", HTTP_POST, perf_done, perf_part);        // and a performance report (GET /perf: serve_web)
    g_web.onNotFound(serve_web);  // every other path goes to web_pages.cpp
    g_web.begin();
    web_started = true;
  }
  if (MDNS.begin(kHostname)) {
    MDNS.addService("trainerlink", "tcp", TL_TCP_PORT);
    MDNS.addService("http", "tcp", 80);
  }
  snprintf(g_ip, sizeof g_ip, "%s", WiFi.localIP().toString().c_str());
  g_net_up = true;
}

void network(uint32_t now) {
  if (WiFi.status() != WL_CONNECTED) {
    if (g_net_up) {  // Wi-Fi dropped: the game has gone too
      g_net_up = false;
      g_ip[0] = 0;
      g_link.disconnected();
      g_sink.client.stop();
    }
    return;  // the Wi-Fi library reconnects by itself
  }
  if (!g_net_up) start_network_services();

  // A new client replaces the old (SPEC.md, Transport).
  WiFiClient incoming = g_server.accept();
  if (incoming) {
    Serial.printf("[link] client from %s%s\n", incoming.remoteIP().toString().c_str(),
                  g_link.has_client() ? " (replacing the old one)" : "");
    if (g_link.has_client()) {
      g_link.disconnected();
      g_sink.client.stop();
    }
    g_xbox.game_seen(incoming.remoteIP());  // where the Xbox is, for the Launch button
    incoming.setNoDelay(true);
    g_sink.client = incoming;
    g_link.connected(now);
  }

  if (g_link.has_client()) {
    if (!g_sink.client.connected()) {
      Serial.println("[link] client gone");
      g_link.disconnected();
      g_sink.client.stop();
    } else {
      int n;
      while ((n = g_sink.client.available()) > 0) {
        int got = g_sink.client.read(g_rx, n > (int)sizeof g_rx ? sizeof g_rx : n);
        if (got <= 0) break;
        g_link.received(g_rx, (size_t)got, now);
      }
    }
  }

  g_web.handleClient();

  // Discovery: answer every probe (SPEC.md, Discovery).
  int size = g_udp.parsePacket();
  if (size > 0) {
    uint8_t in[64], out[64];
    int got = g_udp.read(in, sizeof in);
    if (got > 0 && tl_is_probe(in, (size_t)got)) {
      size_t len = tl_pack_probe_reply(out, sizeof out, kName);
      g_udp.beginPacket(g_udp.remoteIP(), g_udp.remotePort());
      g_udp.write(out, len);
      g_udp.endPacket();
    }
  }
}

View gather(uint32_t now) {
  View v;
  v.wifi = WiFi.status() == WL_CONNECTED;
#ifdef NO_SECRETS
  v.ssid = "No Wi-Fi set";
#else
  v.ssid = WIFI_SSID;
#endif
  v.ip = g_ip;
  v.trainer = g_trainer.describe();
  v.game = g_link.game_ready();
  v.game_name = g_link.game_name();
  v.has_display = g_link.has_display();
  v.display = g_link.display();
  v.has_menu = g_link.has_menu();
  v.menu = &g_link.menu();
  v.has_choice = g_link.has_choice();
  v.choice = &g_link.choice();
  v.has_power = g_telemetry.power_3s(now, &v.power);
  v.has_cadence = g_telemetry.cadence(now, &v.cadence);
  v.has_hr = g_telemetry.heart_rate(now, &v.hr);
  v.brightness = g_brightness;
  if (g_xbox.set_up()) {
    switch (g_launch.state(now)) {
      case Launcher::State::Idle: v.launch = LaunchShow::Ready; break;
      case Launcher::State::Starting: v.launch = LaunchShow::Starting; break;
      case Launcher::State::Started: v.launch = LaunchShow::Started; break;
      case Launcher::State::Failed: v.launch = LaunchShow::Failed; break;
    }
    v.launch_error = launch_error_text(g_launch.error());
    v.launch_step = g_xbox.step();
    if (g_xbox_note[0] && now - g_xbox_note_at < 6000) v.xbox_note = g_xbox_note;
  }
  return v;
}

// Every 2 s on the serial port: what the trainer sends and what reaches the
// game, so a link can be checked without the game's own log.
void log_status(uint32_t now) {
  static uint32_t last = 0, notified = 0, notifies = 0, results = 0;
  if (now - last < 2000) return;
  last = now;
  tl_bridge_state t = g_trainer.describe();
  int power = 0;
  bool has_power = g_telemetry.power_3s(now, &power);
  Serial.printf(
      "[status] wifi %d, trainer %d, game %s (%s), subs %08llx, from trainer %u (+%u), to game notify %u (+%u) "
      "result %u (+%u, %u errors) other %u, ble errors %u, short writes %u, power %s%u\n",
      WiFi.status() == WL_CONNECTED, t.state, g_link.game_ready() ? "ready" : g_link.has_client() ? "no hello" : "none",
      g_link.game_name(), (unsigned long long)g_link.subscriptions(), (unsigned)g_trainer.notified_count,
      (unsigned)(g_trainer.notified_count - notified), (unsigned)g_sink.notifies, (unsigned)(g_sink.notifies - notifies),
      (unsigned)g_sink.results, (unsigned)(g_sink.results - results), (unsigned)g_sink.result_errors,
      (unsigned)g_sink.others, (unsigned)g_trainer.done_errors, (unsigned)g_sink.short_writes, has_power ? "" : "none ",
      (unsigned)power);
  notified = g_trainer.notified_count;
  notifies = g_sink.notifies;
  results = g_sink.results;
}

void act(Action a, uint32_t now) {
  switch (a) {
    case Action::ShiftUp: g_link.input(TL_SHIFT_UP); break;
    case Action::ShiftDown: g_link.input(TL_SHIFT_DOWN); break;
    case Action::Pause: g_link.input(TL_PAUSE); break;
    case Action::ReleaseTrainer: g_trainer.release(); break;
    case Action::TakeTrainer: g_trainer.take(); break;
    case Action::ForgetTrainer: g_trainer.forget(); break;
    case Action::Brightness:
      g_brightness = (uint8_t)((g_brightness + 1) % kBrightnessLevels);
      M5.Display.setBrightness(kBrightness[g_brightness]);
      g_prefs.putUChar("bright", g_brightness);
      break;
    case Action::MenuBack: g_link.menu_input(TL_MENU_BACK, 0); break;
    case Action::MenuChoose: g_link.menu_input(TL_MENU_CHOOSE, g_ui.action_value()); break;
    case Action::MenuAction: g_link.menu_input(TL_MENU_ACTION, 0); break;
    case Action::MenuLess: g_link.menu_input(TL_MENU_LESS, 0); break;
    case Action::MenuMore: g_link.menu_input(TL_MENU_MORE, 0); break;
    case Action::MenuFocus: g_link.menu_input(TL_MENU_FOCUS, g_ui.action_value()); break;
    case Action::PickLeft: g_link.choice_input(TL_SIDE_LEFT); break;
    case Action::PickRight: g_link.choice_input(TL_SIDE_RIGHT); break;
    case Action::LaunchGame:
      if (g_launch.press(now)) {
        Serial.println("[xbox] launch pressed");
        if (!g_xbox.start()) g_launch.finished(LaunchError::NotSetUp, now);
      }
      break;
    case Action::XboxOff:
      if (g_xbox.start_power_off()) {
        Serial.println("[xbox] turn off pressed");
        g_xbox_note = "Turning Xbox off...";
      } else {
        g_xbox_note = "Xbox busy: try again";
      }
      g_xbox_note_at = now;
      break;
    case Action::None: break;
  }
}

}  // namespace

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  // The serial log is for debugging only: if a computer is plugged in but
  // nothing reads the port, drop it rather than stall the loop.
  Serial.setTxTimeoutMs(0);
  g_prefs.begin("bridge", false);
  g_brightness = g_prefs.getUChar("bright", 2) % kBrightnessLevels;
  M5.Display.setBrightness(kBrightness[g_brightness]);
  // Off-screen drawing if there's room for it, else straight to the screen.
  g_sprite.setColorDepth(16);
  g_have_sprite = g_sprite.createSprite(kScreenW, kScreenH) != nullptr;
  Serial.printf("[boot] reset reason %d\n", (int)esp_reset_reason());  // 4 panic, 5-7 watchdogs
  Serial.printf("%s %d.%d.%d, screen %dx%d, sprite %s\n", kName, kFirmware.major, kFirmware.minor, kFirmware.patch,
                (int)M5.Display.width(), (int)M5.Display.height(), g_have_sprite ? "yes" : "no");

  WiFi.mode(WIFI_STA);
  WiFi.setHostname(kHostname);
  WiFi.setAutoReconnect(true);
  if (WIFI_SSID[0]) WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  g_trainer.begin(&g_link, &g_telemetry);
  g_xbox.begin(XBOX_HOST, XBOX_PORTAL_USER, XBOX_PORTAL_PASSWORD, XBOX_PACKAGE_FAMILY);
  g_ui.show_splash(millis() + 2500);  // Trailhead's emblem while Wi-Fi comes up
}

void loop() {
  M5.update();
  uint32_t now = millis();
  network(now);
  g_trainer.poll(now);
  g_link.tick(now);
  log_status(now);

  View v = gather(now);
  bool down = M5.Touch.getCount() > 0;
  int x = 0, y = 0;
  if (down) {
    const auto& t = M5.Touch.getDetail(0);
    down = t.isPressed();
    x = t.x;
    y = t.y;
  }
  Gesture g = g_gestures.update(down, x, y, now);
  if (g.kind != Gesture::None) act(g_ui.handle(g, v, now), now);
  LaunchError launched;
  bool was_power_off = g_xbox.powering_off();
  if (g_xbox.finished(&launched)) {
    if (was_power_off) {
      Serial.printf("[xbox] turn off done: %s\n", launched == LaunchError::None ? "ok" : launch_error_text(launched));
      g_xbox_note = launched == LaunchError::None ? "Xbox turning off" : launch_error_text(launched);
      g_xbox_note_at = now;
      if (launched == LaunchError::None) g_bridge_off_at = now + kBridgeOffDelayMs;
    } else {
      Serial.printf("[xbox] launch done: %s\n", launched == LaunchError::None ? "started" : launch_error_text(launched));
      g_launch.finished(launched, now);
    }
  }

  // The Xbox is going off, so the bridge does too (the side button, or a touch when it only sleeps, turns it back on).
  if (g_bridge_off_at && (int32_t)(now - g_bridge_off_at) >= 0) {
    Serial.println("[power] bridge off");
    Serial.flush();
    g_trainer.release();  // let the Hub go cleanly
    delay(300);
    M5.Display.setBrightness(0);
    M5.Power.powerOff();
    // Still here: powered over USB, with no battery to cut. Sleep instead,
    // screen off; a touch (or the side button) starts it again.
    Serial.println("[power] no power-off on USB: sleeping");
    Serial.flush();
    M5.Display.sleep();
    M5.Power.deepSleep(0, true);
  }

  if (now - g_last_frame >= kFrameMs) {
    g_last_frame = now;
    if (g_have_sprite) {
      GfxCanvas c(g_sprite);
      g_ui.draw(c, gather(now), now);
      g_sprite.pushSprite(0, 0);
    } else {
      GfxCanvas c(M5.Display);
      g_ui.draw(c, gather(now), now);
    }
  }
  delay(1);
}

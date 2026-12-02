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
#include <WiFi.h>
#include <WiFiUdp.h>

#include "ble_trainer.h"
#include "gfx_canvas.h"
#include "link_server.h"
#include "telemetry.h"
#include "ui.h"

#if __has_include("secrets.h")
#include "secrets.h"
#else
#define WIFI_SSID ""
#define WIFI_PASSWORD ""
#define NO_SECRETS 1  // builds (for CI), but shows "No Wi-Fi set" until include/secrets.h exists
#endif

using namespace bridge;

namespace {

const char* kName = "Trainer bridge";
const char* kHostname = "trainer-bridge";
const Firmware kFirmware{0, 1, 0};
const uint8_t kBrightness[kBrightnessLevels] = {40, 90, 160, 255};  // UNVERIFIED: pick by eye on the board
const uint32_t kFrameMs = 100;

class ClientSink : public Sink {
 public:
  WiFiClient client;
  void send(const uint8_t* data, size_t n) override {
    if (client.connected() && client.write(data, n) != n) client.stop();
  }
  void close() override { client.stop(); }
};

WiFiServer g_server(TL_TCP_PORT);
WiFiUDP g_udp;
ClientSink g_sink;
BleTrainer g_trainer;
LinkServer g_link(g_trainer, g_sink, kName, kFirmware);
Telemetry g_telemetry;
Ui g_ui;
GestureReader g_gestures;
Preferences g_prefs;
M5Canvas g_sprite(&M5.Display);
bool g_have_sprite = false;
bool g_net_up = false;
uint8_t g_brightness = 2;
uint32_t g_last_frame = 0;
char g_ip[16] = "";
uint8_t g_rx[1460];

void start_network_services() {
  g_server.begin();
  g_server.setNoDelay(true);
  g_udp.begin(TL_UDP_PORT);
  if (MDNS.begin(kHostname)) MDNS.addService("trainerlink", "tcp", TL_TCP_PORT);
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
    if (g_link.has_client()) {
      g_link.disconnected();
      g_sink.client.stop();
    }
    incoming.setNoDelay(true);
    g_sink.client = incoming;
    g_link.connected(now);
  }

  if (g_link.has_client()) {
    if (!g_sink.client.connected()) {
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
  v.has_power = g_telemetry.power_3s(now, &v.power);
  v.has_cadence = g_telemetry.cadence(now, &v.cadence);
  v.has_hr = g_telemetry.heart_rate(now, &v.hr);
  v.brightness = g_brightness;
  return v;
}

void act(Action a) {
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
    case Action::None: break;
  }
}

}  // namespace

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  g_prefs.begin("bridge", false);
  g_brightness = g_prefs.getUChar("bright", 2) % kBrightnessLevels;
  M5.Display.setBrightness(kBrightness[g_brightness]);
  // Off-screen drawing if there's room for it, else straight to the screen.
  g_sprite.setColorDepth(16);
  g_have_sprite = g_sprite.createSprite(kScreenW, kScreenH) != nullptr;
  Serial.printf("%s %d.%d.%d, screen %dx%d, sprite %s\n", kName, kFirmware.major, kFirmware.minor, kFirmware.patch,
                (int)M5.Display.width(), (int)M5.Display.height(), g_have_sprite ? "yes" : "no");

  WiFi.mode(WIFI_STA);
  WiFi.setHostname(kHostname);
  WiFi.setAutoReconnect(true);
  if (WIFI_SSID[0]) WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  g_trainer.begin(&g_link, &g_telemetry);
}

void loop() {
  M5.update();
  uint32_t now = millis();
  network(now);
  g_trainer.poll(now);
  g_link.tick(now);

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
  if (g.kind != Gesture::None) act(g_ui.handle(g, v, now));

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

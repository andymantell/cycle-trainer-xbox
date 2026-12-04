#include "xbox_launch.h"

#include <ESPmDNS.h>
#include <NetworkClientSecure.h>
#include <WiFi.h>

using namespace bridge;

namespace {

const uint16_t kPortalPort = 11443;
const int32_t kConnectMs = 1500;     // a console that's there answers in well under this
const int32_t kSweepMs = 150;        // per address when sweeping the /24
const uint32_t kReplyMs = 10000;     // the whole of one reply
const uint32_t kTaskStack = 12288;   // TLS needs a deep stack

// Reads one reply into r. False if the connection died first.
bool read_reply(NetworkClient& c, HttpReader& r) {
  char buf[512];
  uint32_t start = millis();
  while (!r.done() && !r.failed() && millis() - start < kReplyMs) {
    int n = c.available();
    if (n <= 0) {
      if (!c.connected()) break;
      delay(5);
      continue;
    }
    n = c.read((uint8_t*)buf, n > (int)sizeof buf ? sizeof buf : n);
    if (n > 0) r.feed(buf, (size_t)n);
  }
  return r.status() > 0;
}

void finder_body(void* ctx, const char* data, size_t n) { static_cast<PackageFinder*>(ctx)->feed(data, n); }

}  // namespace

void XboxLauncher::begin(const char* host, const char* user, const char* password, const char* family) {
  snprintf(host_, sizeof host_, "%s", host);
  snprintf(user_, sizeof user_, "%s", user);
  snprintf(password_, sizeof password_, "%s", password);
  snprintf(family_, sizeof family_, "%s", family);
  prefs_.begin("xbox", false);
}

void XboxLauncher::game_seen(IPAddress ip) { game_ip_ = ip; }

bool XboxLauncher::start() { return begin_task(false); }
bool XboxLauncher::start_power_off() { return begin_task(true); }

bool XboxLauncher::begin_task(bool power_off) {
  if (busy_ || !set_up()) return false;
  busy_ = true;
  done_ = false;
  power_off_ = power_off;
  if (xTaskCreate(task, "xbox", kTaskStack, this, 1, nullptr) != pdPASS) {
    busy_ = false;
    result_ = LaunchError::Refused;
    done_ = true;
  }
  return true;
}

bool XboxLauncher::finished(LaunchError* e) {
  if (!done_) return false;
  done_ = false;
  *e = result_;
  return true;
}

void XboxLauncher::task(void* self) {
  auto* me = static_cast<XboxLauncher*>(self);
  LaunchError e = me->power_off_ ? me->run_power_off() : me->run();
  me->result_ = e;
  me->busy_ = false;
  me->done_ = true;
  vTaskDelete(nullptr);
}

bool XboxLauncher::already_tried(IPAddress ip) {
  for (int i = 0; i < tried_count_; i++)
    if (tried_[i] == ip) return true;
  if (tried_count_ < (int)(sizeof tried_ / sizeof tried_[0])) tried_[tried_count_++] = ip;
  return false;
}

LaunchError XboxLauncher::try_console(IPAddress ip, uint16_t port) {
  Serial.printf("[xbox] trying %s:%u (heap %u)\n", ip.toString().c_str(), port, (unsigned)ESP.getFreeHeap());
  NetworkClientSecure c;
  c.setInsecure();  // the portal's certificate is self-signed
  c.setHandshakeTimeout(8);
  if (!c.connect(ip, port, kConnectMs)) return LaunchError::NoConsole;
  step_ = "Finding the game";

  char auth[200];
  basic_auth(user_, password_, auth, sizeof auth);
  char head[1024];

  // Is it the console with the game on it? The reply also carries the CSRF token.
  PackageFinder finder(family_);
  HttpReader list(finder_body, &finder);
  snprintf(head, sizeof head,
           "GET /api/app/packagemanager/packages HTTP/1.1\r\nHost: %s\r\nAuthorization: %s\r\n"
           "Connection: keep-alive\r\n\r\n",
           ip.toString().c_str(), auth);
  c.print(head);
  if (!read_reply(c, list)) return LaunchError::NoConsole;
  Serial.printf("[xbox] package list: %d\n", list.status());
  if (list.status() == 401 || list.status() == 403) return LaunchError::BadLogin;
  if (list.status() != 200) return LaunchError::Refused;
  if (!finder.found()) return LaunchError::NotInstalled;
  char csrf[64];
  snprintf(csrf, sizeof csrf, "%s", list.csrf());

  char path[512];
  if (!launch_path(finder.aumid(), finder.full_name(), path, sizeof path)) return LaunchError::Refused;
  if (!list.keep_alive() || !c.connected()) {
    c.stop();
    if (!c.connect(ip, port, kConnectMs)) return LaunchError::NoConsole;
  }
  HttpReader launch;
  step_ = "Starting the game";
  snprintf(head, sizeof head,
           "POST %s HTTP/1.1\r\nHost: %s\r\nAuthorization: %s\r\nCookie: CSRF-Token=%s\r\nX-CSRF-Token: %s\r\n"
           "Content-Length: 0\r\nConnection: close\r\n\r\n",
           path, ip.toString().c_str(), auth, csrf, csrf);
  c.print(head);
  memset(auth, 0, sizeof auth);
  memset(head, 0, sizeof head);
  bool replied = read_reply(c, launch);
  c.stop();
  Serial.printf("[xbox] launch: %d\n", launch.status());
  if (!replied) return LaunchError::NoConsole;
  LaunchError e = launch_error_for_status(launch.status());
  if (e == LaunchError::None) {
    prefs_.putString("ip", ip.toString());
  }
  return e;
}

// Any authenticated GET for the CSRF token, then the shutdown.
LaunchError XboxLauncher::try_power_off(IPAddress ip, uint16_t port) {
  Serial.printf("[xbox] turning off %s:%u\n", ip.toString().c_str(), port);
  NetworkClientSecure c;
  c.setInsecure();
  c.setHandshakeTimeout(8);
  if (!c.connect(ip, port, kConnectMs)) return LaunchError::NoConsole;
  char auth[200], head[512];
  basic_auth(user_, password_, auth, sizeof auth);
  HttpReader info;
  snprintf(head, sizeof head,
           "GET /api/os/info HTTP/1.1\r\nHost: %s\r\nAuthorization: %s\r\nConnection: keep-alive\r\n\r\n",
           ip.toString().c_str(), auth);
  c.print(head);
  if (!read_reply(c, info)) return LaunchError::NoConsole;
  if (info.status() == 401 || info.status() == 403) return LaunchError::BadLogin;
  if (info.status() != 200 || !info.csrf()[0]) return LaunchError::Refused;
  char csrf[64];
  snprintf(csrf, sizeof csrf, "%s", info.csrf());
  if (!info.keep_alive() || !c.connected()) {
    c.stop();
    if (!c.connect(ip, port, kConnectMs)) return LaunchError::NoConsole;
  }
  HttpReader off;
  snprintf(head, sizeof head,
           "POST /api/control/shutdown HTTP/1.1\r\nHost: %s\r\nAuthorization: %s\r\nCookie: CSRF-Token=%s\r\n"
           "X-CSRF-Token: %s\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
           ip.toString().c_str(), auth, csrf, csrf);
  c.print(head);
  memset(auth, 0, sizeof auth);
  memset(head, 0, sizeof head);
  bool replied = read_reply(c, off);
  c.stop();
  Serial.printf("[xbox] shutdown: %d\n", off.status());
  if (!replied) return LaunchError::None;  // going down mid-reply is a yes too
  return launch_error_for_status(off.status());
}

// Only a console that's awake can be turned off: the addresses we know, then mDNS.
LaunchError XboxLauncher::run_power_off() {
  tried_count_ = 0;
  step_ = "Turning off the Xbox";
  LaunchError worst = LaunchError::NoConsole;
  auto attempt = [&](IPAddress ip, uint16_t port) -> bool {
    if (ip == IPAddress() || already_tried(ip)) return false;
    LaunchError e = try_power_off(ip, port);
    if (e == LaunchError::None) return true;
    if (e != LaunchError::NoConsole) worst = e;
    return false;
  };
  IPAddress ip;
  if (host_[0] && ip.fromString(host_) && attempt(ip, kPortalPort)) return LaunchError::None;
  String saved = prefs_.getString("ip", "");
  if (saved.length() && ip.fromString(saved) && attempt(ip, kPortalPort)) return LaunchError::None;
  if (attempt(game_ip_, kPortalPort)) return LaunchError::None;
  int n = MDNS.queryService("wdp", "tcp");
  for (int i = 0; i < n; i++)
    if (MDNS.txt(i, "D").indexOf("Xbox") >= 0 && attempt(MDNS.address(i), MDNS.port(i) ? MDNS.port(i) : kPortalPort))
      return LaunchError::None;
  return worst;
}

LaunchError XboxLauncher::run() {
  tried_count_ = 0;
  step_ = "Finding the Xbox";
  // The worst answer seen so far, in the order that's most use to the rider.
  LaunchError worst = LaunchError::NoConsole;
  auto note = [&](LaunchError e) {
    if (e == LaunchError::BadLogin || (e == LaunchError::NotInstalled && worst != LaunchError::BadLogin) ||
        (e == LaunchError::Refused && worst == LaunchError::NoConsole))
      worst = e;
  };
  auto attempt = [&](IPAddress ip, uint16_t port) -> bool {
    if (ip == IPAddress() || already_tried(ip)) return false;
    LaunchError e = try_console(ip, port);
    if (e == LaunchError::None) return true;
    note(e);
    return false;
  };

  // 1-3: the addresses we know.
  IPAddress ip;
  if (host_[0]) {
    if (ip.fromString(host_)) {
      if (attempt(ip, kPortalPort)) return LaunchError::None;
    } else {
      ip = MDNS.queryHost(host_);  // a name such as XBOXONE (".local" left off)
      if (attempt(ip, kPortalPort)) return LaunchError::None;
    }
  }
  String saved = prefs_.getString("ip", "");
  if (saved.length() && ip.fromString(saved) && attempt(ip, kPortalPort)) return LaunchError::None;
  if (attempt(game_ip_, kPortalPort)) return LaunchError::None;

  // 4: mDNS. Device Portal advertises itself; the TXT record says which kind of device.
  int n = MDNS.queryService("wdp", "tcp");
  Serial.printf("[xbox] mDNS: %d Device Portal(s)\n", n);
  for (int i = 0; i < n; i++) {
    if (MDNS.txt(i, "D").indexOf("Xbox") < 0) continue;
    uint16_t port = MDNS.port(i) ? MDNS.port(i) : kPortalPort;
    if (attempt(MDNS.address(i), port)) return LaunchError::None;
  }

  if (worst != LaunchError::NoConsole) return worst;  // a console answered: waking won't help

  // 5: sweep the /24 for the portal's port, then try what answers.
  step_ = "Searching the network";
  IPAddress me = WiFi.localIP(), mask = WiFi.subnetMask();
  if (mask[0] == 255 && mask[1] == 255 && mask[2] == 255) {
    Serial.println("[xbox] sweeping the network for port 11443");
    for (int h = 1; h < 255; h++) {
      IPAddress cand(me[0], me[1], me[2], h);
      if (cand == me) continue;
      NetworkClient probe;
      bool open = probe.connect(cand, kPortalPort, kSweepMs);
      probe.stop();
      if (open && attempt(cand, kPortalPort)) return LaunchError::None;
    }
  }
  return worst;
}

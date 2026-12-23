// The firmware's link server on a PC, over real sockets, with a simulated
// trainer: what the ESP32 will do, minus Wi-Fi, Bluetooth and the screen.
//
//   ./bridge_sim                      # TCP 36900, probes on UDP 36901
//   ./bridge_sim --port 0 --udp-port 0 --port-file p.txt   # any free ports, written to a file
//   python3 tools/fakegame.py 127.0.0.1 --check
//
// Keys (type then Enter): u shift up, d shift down, p pause, drop, release,
// attach, w <watts>, q quit. In a menu the game sent: back, c <item>, ok, -, +.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <string>

#include "fake_trainer.h"
#include "link_server.h"
#include "telemetry.h"

using namespace bridge;

namespace {

const char* kName = "Bridge sim";
const Firmware kFirmware{0, 2, 0};

uint32_t millis() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  uint32_t ms = (uint32_t)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
  return ms ? ms : 1;
}

class SocketSink : public Sink {
 public:
  int fd = -1;
  void send(const uint8_t* data, size_t n) override {
    while (fd >= 0 && n) {
      ssize_t k = ::send(fd, data, n, MSG_NOSIGNAL);
      if (k <= 0) {
        close();
        return;
      }
      data += k;
      n -= (size_t)k;
    }
  }
  void close() override {
    if (fd >= 0) ::close(fd);
    fd = -1;
  }
};

int listen_on(int type, int port, int* bound) {
  int fd = socket(AF_INET, type, 0);
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  if (type == SOCK_DGRAM) setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_ANY);
  a.sin_port = htons((uint16_t)port);
  if (bind(fd, (sockaddr*)&a, sizeof a) < 0 || (type == SOCK_STREAM && listen(fd, 4) < 0)) {
    perror("bind");
    exit(1);
  }
  socklen_t len = sizeof a;
  getsockname(fd, (sockaddr*)&a, &len);
  *bound = ntohs(a.sin_port);
  return fd;
}

const char* kScreens[] = {"menu", "riding", "paused", "finished"};

}  // namespace

int main(int argc, char** argv) {
  int port = TL_TCP_PORT, udp_port = TL_UDP_PORT;
  bool discovery = true, quiet = false;
  const char* port_file = nullptr;
  FakeTrainer trainer;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
    else if (a == "--udp-port" && i + 1 < argc) udp_port = atoi(argv[++i]);
    else if (a == "--no-discovery") discovery = false;
    else if (a == "--hz" && i + 1 < argc) trainer.hz = atof(argv[++i]);
    else if (a == "--sync") trainer.async = false;
    else if (a == "--quiet") quiet = true;
    else if (a == "--port-file" && i + 1 < argc) port_file = argv[++i];
    else {
      fprintf(stderr, "usage: %s [--port N] [--udp-port N] [--no-discovery] [--hz N] [--sync] [--quiet] [--port-file F]\n",
              argv[0]);
      return 2;
    }
  }
  signal(SIGPIPE, SIG_IGN);

  SocketSink sink;
  LinkServer link(trainer, sink, kName, kFirmware);
  Telemetry telemetry;
  trainer.attach(&link);
  trainer.on_notify = [&](uint8_t, uint16_t uuid, const uint8_t* v, size_t n) { telemetry.feed(uuid, v, n, millis()); };

  int tcp = listen_on(SOCK_STREAM, port, &port);
  int udp = discovery ? listen_on(SOCK_DGRAM, udp_port, &udp_port) : -1;
  printf("[sim] listening on %d%s\n", port, discovery ? (", probes on " + std::to_string(udp_port)).c_str() : "");
  fflush(stdout);
  if (port_file) {
    FILE* f = fopen(port_file, "w");
    fprintf(f, "%d %d\n", port, udp_port);
    fclose(f);
  }

  uint32_t display_seen = 0, menu_seen = 0, choice_seen = 0, last_log = millis();
  std::string line;
  bool stdin_open = true;
  for (;;) {
    pollfd fds[4];
    int n = 0;
    fds[n++] = {tcp, POLLIN, 0};
    fds[n++] = {stdin_open ? STDIN_FILENO : -1, POLLIN, 0};
    if (udp >= 0) fds[n++] = {udp, POLLIN, 0};
    int client_at = -1;
    if (sink.fd >= 0) {
      client_at = n;
      fds[n++] = {sink.fd, POLLIN, 0};
    }
    poll(fds, (nfds_t)n, 10);
    uint32_t now = millis();

    if (fds[0].revents & POLLIN) {
      int fd = accept(tcp, nullptr, nullptr);
      if (fd >= 0) {
        if (sink.fd >= 0) {  // a new client replaces the old
          if (!quiet) printf("[sim] new client: dropping the old one\n");
          link.disconnected();
          sink.close();
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        sink.fd = fd;
        link.connected(now);
        if (!quiet) printf("[sim] client connected\n");
      }
    }
    if (client_at >= 0 && fds[client_at].revents & (POLLIN | POLLHUP | POLLERR)) {
      uint8_t buf[4096];
      ssize_t k = recv(sink.fd, buf, sizeof buf, MSG_DONTWAIT);
      if (k > 0) {
        link.received(buf, (size_t)k, now);
      } else if (k == 0 || errno != EAGAIN) {
        if (!quiet) printf("[sim] client gone\n");
        link.disconnected();
        sink.close();
      }
    }
    if (udp >= 0) {
      for (int i = 0; i < n; i++) {
        if (fds[i].fd != udp || !(fds[i].revents & POLLIN)) continue;
        uint8_t in[256], out[64];
        sockaddr_in from{};
        socklen_t flen = sizeof from;
        ssize_t k = recvfrom(udp, in, sizeof in, 0, (sockaddr*)&from, &flen);
        if (k > 0 && tl_is_probe(in, (size_t)k)) {
          size_t len = tl_pack_probe_reply(out, sizeof out, kName);
          tl_put16(out + 7, (uint16_t)port);  // the header always says 36900; this sim may be elsewhere
          sendto(udp, out, len, 0, (sockaddr*)&from, flen);
        }
      }
    }
    if (fds[1].revents & POLLIN) {
      char c;
      ssize_t k;
      while ((k = read(STDIN_FILENO, &c, 1)) == 1 && c != '\n') line += c;
      if (k == 0) stdin_open = false;  // end of input: stop watching it
      if (line == "u") link.input(TL_SHIFT_UP);
      else if (line == "d") link.input(TL_SHIFT_DOWN);
      else if (line == "p") link.input(TL_PAUSE);
      else if (line == "back") link.menu_input(TL_MENU_BACK, 0);
      else if (line.rfind("c ", 0) == 0) link.menu_input(TL_MENU_CHOOSE, (uint8_t)atoi(line.c_str() + 2));
      else if (line == "ok") link.menu_input(TL_MENU_ACTION, 0);
      else if (line == "-") link.menu_input(TL_MENU_LESS, 0);
      else if (line == "+") link.menu_input(TL_MENU_MORE, 0);
      else if (line == "left") link.choice_input(TL_SIDE_LEFT);
      else if (line == "right") link.choice_input(TL_SIDE_RIGHT);
      else if (line == "drop") trainer.drop(now);
      else if (line == "release") trainer.release();
      else if (line == "attach") trainer.attach_trainer();
      else if (line.rfind("w ", 0) == 0) trainer.effort = atof(line.c_str() + 2);
      else if (line == "q") break;
      else if (!line.empty()) printf("keys: u d p drop release attach w <watts> q; menus: back, c <item>, ok, -, +; choices: left, right\n");
      line.clear();
    }

    trainer.step(now);
    link.tick(now);

    if (!quiet && link.display_count() != display_seen) {
      display_seen = link.display_count();
      const tl_display& d = link.display();
      printf("[sim] display: %s, gear %d/%d, grade %.1f%%, target %d W, %u s, %u m\n", kScreens[d.screen % 4], d.gear,
             d.gear_count, d.grade_tenths / 10.0, d.target_watts, d.elapsed_s, d.distance_m);
    }
    if (!quiet && link.menu_count() != menu_seen) {
      menu_seen = link.menu_count();
      const tl_menu& m = link.menu();
      static const char* layouts[] = {"none", "list", "cards", "value", "summary", "grid"};
      printf("[sim] menu %d (%s): '%s'%s%s%s\n", m.id, m.layout < 6 ? layouts[m.layout] : "?", m.title,
             m.action[0] ? ", button " : "", m.action, m.flags & TL_MENU_HAS_BACK ? ", back" : "");
      for (int i = 0; i < m.count; i++)
        printf("[sim]   %c %d: %s%s%s\n", i == m.selected ? '>' : ' ', i, m.items[i].label,
               m.items[i].detail[0] ? " / " : "", m.items[i].detail);
    }
    if (!quiet && link.choice_count() != choice_seen) {
      choice_seen = link.choice_count();
      const tl_choice& ch = link.choice();
      static const char* sides[] = {"neither", "left", "right"};
      if (link.has_choice())
        printf("[sim] choice %d: '%s', left '%s', right '%s', going %s\n", ch.id, ch.title, ch.left, ch.right,
               sides[ch.current % 3]);
      else
        printf("[sim] choice gone\n");
    }
    if (!quiet && now - last_log >= 5000) {
      last_log = now;
      int w = 0, c = 0, h = 0;
      bool hw = telemetry.power_3s(now, &w), hc = telemetry.cadence(now, &c), hh = telemetry.heart_rate(now, &h);
      printf("[sim] screen: %s W (3 s), %s rpm, %s bpm\n", hw ? std::to_string(w).c_str() : "--",
             hc ? std::to_string(c).c_str() : "--", hh ? std::to_string(h).c_str() : "--");
    }
    fflush(stdout);
  }
  return 0;
}

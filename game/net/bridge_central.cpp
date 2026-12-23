#include "bridge_central.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen_t = int;
static bool wouldBlock() {
  int e = WSAGetLastError();
  return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS;
}
static void closeSock(intptr_t s) { closesocket((SOCKET)s); }
static void setNonBlocking(intptr_t s) {
  u_long on = 1;
  ioctlsocket((SOCKET)s, FIONBIO, &on);
}
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
static bool wouldBlock() { return errno == EINPROGRESS || errno == EWOULDBLOCK || errno == EAGAIN; }
static void closeSock(intptr_t s) { ::close(int(s)); }
static void setNonBlocking(intptr_t s) { fcntl(int(s), F_SETFL, fcntl(int(s), F_GETFL, 0) | O_NONBLOCK); }
#endif

namespace {

#ifdef _WIN32
#define SOCK(s) ((SOCKET)(s))
#else
#define SOCK(s) (int(s))
#endif

bool netInit() {
#ifdef _WIN32
  static bool ok = [] {
    WSADATA d;
    return WSAStartup(MAKEWORD(2, 2), &d) == 0;
  }();
  return ok;
#else
  return true;
#endif
}

bool resolve(const std::string& host, int port, sockaddr_in* out) {
  std::memset(out, 0, sizeof *out);
  out->sin_family = AF_INET;
  out->sin_port = htons(uint16_t(port));
  if (inet_pton(AF_INET, host.c_str(), &out->sin_addr) == 1) return true;
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) return false;
  out->sin_addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
  freeaddrinfo(res);
  return true;
}

std::string uuidText(const uint8_t u[16]) {
  char s[37];
  std::snprintf(s, sizeof s, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2],
                u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
  return s;
}

std::string addressText(const uint8_t a[6]) {
  bool zero = std::all_of(a, a + 6, [](uint8_t b) { return b == 0; });
  if (zero) return "";
  char s[18];
  std::snprintf(s, sizeof s, "%02X:%02X:%02X:%02X:%02X:%02X", a[0], a[1], a[2], a[3], a[4], a[5]);
  return s;
}

const char* statusName(uint8_t s) {
  static const char* names[] = {"ok", "not ready", "bad handle", "Bluetooth error", "timeout", "not supported",
                                "malformed request"};
  return s < 7 ? names[s] : "unknown status";
}

const char* stateName(int s) {
  static const char* names[] = {"scanning", "connecting", "discovering", "ready", "released"};
  return s >= 0 && s < 5 ? names[s] : "unknown";
}

}  // namespace

BridgeCentral::BridgeCentral(Options o) : opt_(std::move(o)), knownHost_(opt_.savedHost) {}

BridgeCentral::~BridgeCentral() { stop(); }

// --- from any thread ------------------------------------------------------

BridgeCentral::Status BridgeCentral::status() const {
  std::lock_guard<std::mutex> l(m_);
  return status_;
}

void BridgeCentral::onInput(std::function<void(const tl_input_event&)> fn) {
  post([this, fn = std::move(fn)]() mutable { onInput_ = std::move(fn); });
}

void BridgeCentral::setDisplay(const tl_display& d) {
  std::lock_guard<std::mutex> l(m_);
  if (haveDisplay_ && std::memcmp(&d, &display_, sizeof d) == 0) return;
  display_ = d;
  haveDisplay_ = displayDirty_ = true;
}

void BridgeCentral::setChoice(const tl_choice& c) {
  std::lock_guard<std::mutex> l(m_);
  if (!haveChoice_ && !(c.flags & TL_CHOICE_OPEN)) return;  // none yet: nothing to take down
  if (haveChoice_ && std::memcmp(&c, &choice_, sizeof c) == 0) return;  // (all bytes: no padding)
  choice_ = c;
  haveChoice_ = choiceDirty_ = true;
}

void BridgeCentral::setMenu(const tl_menu& m) {
  std::lock_guard<std::mutex> l(m_);
  // Compare what goes on the wire, not the unused ends of the strings.
  uint8_t a[TL_MAX_PAYLOAD], b[TL_MAX_PAYLOAD];
  const size_t na = tl_pack_menu(a, sizeof a, &m);
  if (!na) return;
  if (haveMenu_ && na == tl_pack_menu(b, sizeof b, &menu_) && std::memcmp(a, b, na) == 0) return;
  menu_ = m;
  haveMenu_ = menuDirty_ = true;
}

void BridgeCentral::setLastWill(const std::string& charUuid, const Bytes& value) {
  std::lock_guard<std::mutex> l(m_);
  willUuid_ = value.empty() ? "" : bleUuid(charUuid);
  willValue_ = value;
  willDirty_ = true;
}

std::vector<std::string> BridgeCentral::takeLog() {
  std::lock_guard<std::mutex> l(m_);
  std::vector<std::string> out;
  out.swap(log_);
  return out;
}

void BridgeCentral::log(const std::string& s) {
  std::lock_guard<std::mutex> l(m_);
  log_.push_back(s);
  if (log_.size() > 200) log_.erase(log_.begin());
}

bool BridgeCentral::start(std::string* err) {
  if (running_) return true;
  if (!netInit()) {
    if (err) *err = "no network (Winsock didn't start)";
    return false;
  }
  running_ = true;
  {
    std::lock_guard<std::mutex> l(m_);
    status_.link = Link::Searching;
  }
  thread_ = std::thread([this] { run(); });
  return true;
}

void BridgeCentral::post(std::function<void()> fn) {
  std::lock_guard<std::mutex> l(m_);
  posted_.push_back(std::move(fn));
}

void BridgeCentral::every(int ms, std::function<void()> fn) {
  post([this, ms, fn = std::move(fn)]() mutable { timers_.push_back({ms, std::move(fn), now() + ms / 1000.0}); });
}

double BridgeCentral::now() const {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void BridgeCentral::stop() {
  if (!running_.exchange(false)) return;
  if (thread_.joinable()) thread_.join();
  if (sock_ >= 0) closeSock(sock_), sock_ = -1;
  if (udp_ >= 0) closeSock(udp_), udp_ = -1;
  timers_.clear();
  pending_.clear();
  subs_.clear();
  std::lock_guard<std::mutex> l(m_);
  posted_.clear();
}

bool BridgeCentral::has(const std::string& charUuid) const { return handleOf(charUuid) >= 0; }

int BridgeCentral::handleOf(const std::string& charUuid) const {
  std::string u = bleUuid(charUuid);
  std::lock_guard<std::mutex> l(m_);
  if (!trainerReady_) return -1;
  for (size_t i = 0; i < table_.size(); i++)
    if (table_[i].uuid == u) return int(i);
  return -1;
}

// --- BleCentral, on the loop ----------------------------------------------

void BridgeCentral::scan(bool on, std::function<void(const BleDevice&)> found) {
  if (!onLoop()) return post([this, on, found = std::move(found)]() mutable { scan(on, std::move(found)); });
  found_ = on ? std::move(found) : nullptr;
  if (on) reportTrainer();
}

void BridgeCentral::reportTrainer() {
  if (!found_) return;
  BleDevice d;
  {
    std::lock_guard<std::mutex> l(m_);
    if (!trainerReady_) return;
    d.address = status_.trainerAddress;
    d.name = status_.trainerName;
    d.rssi = status_.rssi;
    for (auto& c : table_)
      if (std::find(d.uuids.begin(), d.uuids.end(), c.service) == d.uuids.end()) d.uuids.push_back(c.service);
  }
  auto f = found_;
  f(d);
}

void BridgeCentral::connect(const std::string& address, Done done) {
  if (!onLoop()) return post([this, address, done = std::move(done)]() mutable { connect(address, std::move(done)); });
  bool ready;
  std::string have;
  {
    std::lock_guard<std::mutex> l(m_);
    ready = trainerReady_;
    have = status_.trainerAddress;
  }
  if (ready && (address.empty() || address == have)) {
    gameConnected_ = true;
    return done(true, "");
  }
  wantAddress_ = address;
  connectDone_ = std::move(done);
  connectDeadline_ = now() + opt_.trainerTimeout;
}

void BridgeCentral::disconnect() {
  if (!onLoop()) return post([this] { disconnect(); });
  // The bridge keeps the trainer; this side just stops listening.
  for (auto& [h, fn] : subs_) {
    uint8_t p[2];
    size_t n = tl_pack_subscribe(p, sizeof p, uint8_t(h), 0);
    request(TL_SUBSCRIBE, p, n, nullptr);
  }
  subs_.clear();
  gameConnected_ = false;
  onDisconnect_ = nullptr;
  connectDone_ = nullptr;
}

void BridgeCentral::onDisconnect(std::function<void()> fn) {
  if (!onLoop()) return post([this, fn = std::move(fn)]() mutable { onDisconnect(std::move(fn)); });
  onDisconnect_ = std::move(fn);
}

void BridgeCentral::read(const std::string& charUuid, std::function<void(bool, const Bytes&)> done) {
  if (!onLoop()) return post([this, charUuid, done = std::move(done)]() mutable { read(charUuid, std::move(done)); });
  int h = handleOf(charUuid);
  if (h < 0) return done(false, {});
  uint8_t p[1];
  size_t n = tl_pack_read(p, sizeof p, uint8_t(h));
  request(TL_READ, p, n, [done](uint8_t st, const Bytes& v) { done(st == TL_OK, v); });
}

void BridgeCentral::write(const std::string& charUuid, const Bytes& value, Done done) {
  if (!onLoop())
    return post([this, charUuid, value, done = std::move(done)]() mutable { write(charUuid, value, std::move(done)); });
  int h = handleOf(charUuid);
  if (h < 0) return done(false, "the trainer has no " + charUuid);
  std::vector<uint8_t> p(2 + value.size());
  size_t n = tl_pack_write(p.data(), p.size(), uint8_t(h), 1, value.data(), value.size());
  if (!n) return done(false, "write too long");
  request(TL_WRITE, p.data(), n, [done](uint8_t st, const Bytes&) { done(st == TL_OK, st == TL_OK ? "" : statusName(st)); });
}

void BridgeCentral::subscribe(const std::string& charUuid, std::function<void(const Bytes&)> onValue, Done done) {
  if (!onLoop())
    return post([this, charUuid, onValue = std::move(onValue), done = std::move(done)]() mutable {
      subscribe(charUuid, std::move(onValue), std::move(done));
    });
  int h = handleOf(charUuid);
  if (h < 0) return done(false, "the trainer has no " + charUuid);
  subs_[h] = std::move(onValue);
  uint8_t p[2];
  size_t n = tl_pack_subscribe(p, sizeof p, uint8_t(h), 1);
  request(TL_SUBSCRIBE, p, n, [this, h, done](uint8_t st, const Bytes&) {
    if (st != TL_OK) subs_.erase(h);
    done(st == TL_OK, st == TL_OK ? "" : statusName(st));
  });
}

// --- the loop ---------------------------------------------------------------

void BridgeCentral::run() {
  loopId_ = std::this_thread::get_id();
  while (running_) step(now());
}

void BridgeCentral::step(double t) {
  // Posted work, then timers.
  std::deque<std::function<void()>> work;
  {
    std::lock_guard<std::mutex> l(m_);
    work.swap(posted_);
  }
  for (auto& fn : work) fn();
  for (size_t i = 0; i < timers_.size(); i++)
    if (t >= timers_[i].next) {
      timers_[i].next = t + timers_[i].ms / 1000.0;
      auto fn = timers_[i].fn;
      fn();
    }

  // Requests nobody answered.
  for (auto it = pending_.begin(); it != pending_.end();) {
    if (t > it->second.deadline) {
      auto fn = std::move(it->second.fn);
      it = pending_.erase(it);
      if (fn) fn(TL_TIMEOUT, {});
    } else {
      ++it;
    }
  }
  if (connectDone_ && t > connectDeadline_) {
    auto done = std::move(connectDone_);
    connectDone_ = nullptr;
    done(false, "the bridge hasn't got the trainer");
  }

  manageLink(t);

  // Wait on the sockets, briefly: posted work from other threads is picked
  // up on the next turn.
  fd_set rd, wr, ex;
  FD_ZERO(&rd);
  FD_ZERO(&wr);
  FD_ZERO(&ex);
  intptr_t top = -1;
  if (sock_ >= 0) {
    if (connecting_) FD_SET(SOCK(sock_), &wr);
    else FD_SET(SOCK(sock_), &rd);
    FD_SET(SOCK(sock_), &ex);
    top = std::max(top, sock_);
  }
  if (udp_ >= 0) {
    FD_SET(SOCK(udp_), &rd);
    top = std::max(top, udp_);
  }
  timeval tv{0, 10000};
  if (top < 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return;
  }
  int n = select(int(top + 1), &rd, &wr, &ex, &tv);
  if (n <= 0) return;
  t = now();
  if (udp_ >= 0 && FD_ISSET(SOCK(udp_), &rd)) {
    uint8_t buf[256];
    sockaddr_in from{};
    socklen_t fl = sizeof from;
    int got = int(recvfrom(SOCK(udp_), reinterpret_cast<char*>(buf), sizeof buf, 0, reinterpret_cast<sockaddr*>(&from), &fl));
    tl_probe_reply r;
    if (got > 0 && tl_parse_probe_reply(buf, size_t(got), &r) && sock_ < 0) {
      char ip[INET_ADDRSTRLEN];
      inet_ntop(AF_INET, &from.sin_addr, ip, sizeof ip);
      log(std::string("found bridge \"") + r.name + "\" at " + ip);
      opt_.port = r.port;
      closeSock(udp_), udp_ = -1;
      startConnect(ip, t);
    }
  }
  if (sock_ >= 0 && connecting_ && (FD_ISSET(SOCK(sock_), &wr) || FD_ISSET(SOCK(sock_), &ex))) connectDone(t);
  else if (sock_ >= 0 && !connecting_ && (FD_ISSET(SOCK(sock_), &rd) || FD_ISSET(SOCK(sock_), &ex))) readSocket(t);
}

void BridgeCentral::manageLink(double t) {
  if (sock_ < 0) {
    if (t < retryAt_) return;
    // The host given; else the last one that worked (saved, or found),
    // every few seconds; and probe in between, in case it has moved.
    if (!opt_.host.empty()) return startConnect(opt_.host, t);
    if (!knownHost_.empty() && t >= nextKnownTry_) {
      nextKnownTry_ = t + 5;
      return startConnect(knownHost_, t);
    }
    if (opt_.discover) probe(t);
    return;
  }
  if (connecting_) {
    if (t - connectStarted_ > opt_.connectTimeout) closeLink("no answer from " + host_, 1);
    return;
  }
  // Keepalive (SPEC.md, PING).
  if (t - lastHeard_ > TL_DEAD_AFTER_MS / 1000.0) return closeLink("the bridge went quiet", 1);
  if (t - lastSent_ > TL_PING_AFTER_MS / 1000.0) send(TL_PING, 0, nullptr, 0);

  Link link;
  {
    std::lock_guard<std::mutex> l(m_);
    link = status_.link;
  }
  if (link != Link::Up) return;
  sendDisplayIfDue(t);
  sendMenuIfDue(t);
  sendChoiceIfDue(t);
  bool will;
  {
    std::lock_guard<std::mutex> l(m_);
    will = willDirty_ && trainerReady_;
  }
  if (will) armWill();
}

void BridgeCentral::probe(double t) {
  {
    std::lock_guard<std::mutex> l(m_);
    status_.link = Link::Searching;
  }
  if (udp_ < 0) {
    udp_ = intptr_t(socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP));
    if (udp_ < 0) return;
    int on = 1;
    setsockopt(SOCK(udp_), SOL_SOCKET, SO_BROADCAST, reinterpret_cast<const char*>(&on), sizeof on);
    setNonBlocking(udp_);
  }
  if (t - lastProbe_ < 1) return;
  lastProbe_ = t;
  sockaddr_in to;
  if (!resolve(opt_.probeAddress, opt_.probePort, &to)) return;
  uint8_t p[TL_PROBE_SIZE];
  size_t n = tl_pack_probe(p, sizeof p);
  sendto(SOCK(udp_), reinterpret_cast<const char*>(p), int(n), 0, reinterpret_cast<sockaddr*>(&to), sizeof to);
}

void BridgeCentral::startConnect(const std::string& host, double t) {
  sockaddr_in addr;
  host_ = host;
  {
    std::lock_guard<std::mutex> l(m_);
    status_.link = Link::Connecting;
    status_.host = host;
  }
  if (!resolve(host, opt_.port, &addr)) return closeLink("can't find " + host, 2);
  sock_ = intptr_t(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
  if (sock_ < 0) return closeLink("no socket", 2);
  int on = 1;
  setsockopt(SOCK(sock_), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
  setNonBlocking(sock_);
  connecting_ = true;
  connectStarted_ = t;
  int r = ::connect(SOCK(sock_), reinterpret_cast<sockaddr*>(&addr), sizeof addr);
  if (r == 0) return connectDone(t);
  if (!wouldBlock()) return closeLink("couldn't connect to " + host, 1);
}

void BridgeCentral::connectDone(double t) {
  int err = 0;
  socklen_t len = sizeof err;
  getsockopt(SOCK(sock_), SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len);
  if (err) return closeLink("couldn't connect to " + host_, 1);
  connecting_ = false;
  lastHeard_ = t;
  in_.clear();
  {
    std::lock_guard<std::mutex> l(m_);
    status_.link = Link::Hello;
    status_.connections++;
  }
  log("connected to " + host_ + ":" + std::to_string(opt_.port));
  uint8_t p[2 + 1 + TL_MAX_STRING];
  size_t n = tl_pack_hello(p, sizeof p, opt_.clientName.c_str());
  send(TL_HELLO, 0, p, n);
}

void BridgeCentral::readSocket(double t) {
  uint8_t buf[4096];
  int got = int(recv(SOCK(sock_), reinterpret_cast<char*>(buf), sizeof buf, 0));
  if (got == 0) return closeLink("the bridge closed the connection", 1);
  if (got < 0) {
    if (wouldBlock()) return;
    return closeLink("connection lost", 1);
  }
  lastHeard_ = t;
  in_.insert(in_.end(), buf, buf + got);
  size_t at = 0;
  while (sock_ >= 0) {
    uint8_t type, seq;
    const uint8_t* payload;
    size_t len;
    int used = tl_next(in_.data() + at, in_.size() - at, &type, &seq, &payload, &len);
    if (used < 0) return closeLink("bad frame from the bridge", 1);
    if (used == 0) break;
    // Copy: onFrame may close the link and clear in_.
    std::vector<uint8_t> body(payload, payload + len);
    at += size_t(used);
    onFrame(type, seq, body.data(), body.size(), t);
  }
  if (sock_ >= 0) in_.erase(in_.begin(), in_.begin() + std::min(at, in_.size()));
}

void BridgeCentral::onFrame(uint8_t type, uint8_t seq, const uint8_t* p, size_t len, double t) {
  switch (type) {
    case TL_HELLO_ACK: {
      tl_hello_ack a;
      if (!tl_parse_hello_ack(p, len, &a)) return closeLink("bad HELLO_ACK", 1);
      if (a.status != TL_HELLO_OK) {
        closeLink("the bridge speaks protocol " + std::to_string(a.major) + ", not " + std::to_string(TL_MAJOR), 10);
        std::lock_guard<std::mutex> l(m_);
        status_.link = Link::Refused;
        return;
      }
      {
        std::lock_guard<std::mutex> l(m_);
        status_.link = Link::Up;
        status_.bridgeName = a.name;
        knownHost_ = host_;
        for (int i = 0; i < 3; i++) status_.firmware[i] = a.fw[i];
        displayDirty_ = haveDisplay_;
        menuDirty_ = haveMenu_;
        choiceDirty_ = haveChoice_;
        sentScreen_ = -1;
        willDirty_ = !willUuid_.empty();
      }
      log(std::string("bridge \"") + a.name + "\" firmware " + std::to_string(a.fw[0]) + "." + std::to_string(a.fw[1]) +
          "." + std::to_string(a.fw[2]));
      sendDisplayIfDue(t);
      sendMenuIfDue(t);
      return;
    }
    case TL_PING:
      send(TL_PONG, seq, nullptr, 0);
      return;
    case TL_PONG:
      return;
    case TL_BRIDGE_STATE: {
      tl_bridge_state s;
      if (tl_parse_bridge_state(p, len, &s)) onBridgeState(s);
      return;
    }
    case TL_GATT_TABLE:
      onTable(p, len);
      return;
    case TL_RESULT: {
      auto it = pending_.find(seq);
      if (it == pending_.end()) return;
      auto fn = std::move(it->second.fn);
      pending_.erase(it);
      uint8_t st = len ? p[0] : TL_MALFORMED;
      if (fn) fn(st, len > 1 ? Bytes(p + 1, p + len) : Bytes{});
      return;
    }
    case TL_NOTIFY: {
      if (len < 1) return;
      auto it = subs_.find(p[0]);
      if (it != subs_.end() && it->second) {
        auto fn = it->second;
        fn(Bytes(p + 1, p + len));
      }
      return;
    }
    case TL_INPUT: {
      tl_input_event e;
      if (tl_parse_input(p, len, &e) && onInput_) onInput_(e);
      return;
    }
    default:
      return;  // unknown types are skipped (SPEC.md, Framing)
  }
}

void BridgeCentral::onBridgeState(const tl_bridge_state& s) {
  bool wasReady;
  {
    std::lock_guard<std::mutex> l(m_);
    wasReady = trainerReady_;
    status_.trainerState = s.state;
    status_.rssi = s.rssi;
    status_.trainerAddress = addressText(s.address);
    status_.trainerName = s.name;
    // Ready only once the table follows.
    if (s.state != TL_READY) trainerReady_ = false, table_.clear();
  }
  log(std::string("trainer ") + stateName(s.state) + (s.name[0] ? std::string(": ") + s.name : ""));
  if (wasReady || s.state != TL_READY) trainerGone(std::string("the trainer is ") + stateName(s.state));
}

void BridgeCentral::onTable(const uint8_t* p, size_t len) {
  tl_char chars[TL_MAX_CHARS];
  size_t count = 0;
  if (!tl_parse_gatt_table(p, len, chars, TL_MAX_CHARS, &count)) return log("bad GATT_TABLE");
  {
    std::lock_guard<std::mutex> l(m_);
    table_.clear();
    for (size_t i = 0; i < count; i++) table_.push_back({uuidText(chars[i].service), uuidText(chars[i].uuid), chars[i].props});
    trainerReady_ = true;
    willDirty_ = !willUuid_.empty();
  }
  log("trainer ready, " + std::to_string(count) + " characteristics");
  if (connectDone_) {
    std::string have;
    {
      std::lock_guard<std::mutex> l(m_);
      have = status_.trainerAddress;
    }
    if (wantAddress_.empty() || wantAddress_ == have) {
      auto done = std::move(connectDone_);
      connectDone_ = nullptr;
      gameConnected_ = true;
      done(true, "");
    }
  }
  reportTrainer();
}

// Every handle and subscription is void (SPEC.md, Rules 5).
void BridgeCentral::trainerGone(const std::string& why) {
  subs_.clear();
  auto pending = std::move(pending_);
  pending_.clear();
  if (gameConnected_) {
    gameConnected_ = false;
    log("trainer lost: " + why);
    auto fn = std::move(onDisconnect_);
    onDisconnect_ = nullptr;
    if (fn) fn();
  }
  for (auto& [seq, pd] : pending)
    if (pd.fn) pd.fn(TL_NOT_READY, {});
}

void BridgeCentral::closeLink(const std::string& why, double retryAfter) {
  if (sock_ >= 0) closeSock(sock_), sock_ = -1;
  connecting_ = false;
  in_.clear();
  log(why);
  bool hadTrainer;
  {
    std::lock_guard<std::mutex> l(m_);
    hadTrainer = trainerReady_;
    trainerReady_ = false;
    table_.clear();
    status_.link = Link::Searching;
    status_.trainerState = -1;
  }
  (void)hadTrainer;
  trainerGone(why);
  host_.clear();
  retryAt_ = now() + retryAfter;
}

void BridgeCentral::send(uint8_t type, uint8_t seq, const uint8_t* payload, size_t len) {
  if (sock_ < 0 || connecting_) return;
  std::vector<uint8_t> f(TL_HEADER + len);
  size_t n = tl_frame(f.data(), f.size(), type, seq, payload, len);
  size_t at = 0;
  while (at < n) {
    int sent = int(::send(SOCK(sock_), reinterpret_cast<const char*>(f.data() + at), int(n - at), 0));
    if (sent < 0) {
      if (wouldBlock()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      return closeLink("connection lost while sending", 1);
    }
    at += size_t(sent);
  }
  lastSent_ = now();
}

void BridgeCentral::request(uint8_t type, const uint8_t* payload, size_t len, std::function<void(uint8_t, const Bytes&)> fn) {
  Link link;
  {
    std::lock_guard<std::mutex> l(m_);
    link = status_.link;
  }
  if (link != Link::Up) {
    if (fn) fn(TL_NOT_READY, {});
    return;
  }
  // 1..255, skipping any still waiting.
  uint8_t seq = nextSeq_;
  for (int i = 0; i < 255 && pending_.count(seq); i++) seq = uint8_t(seq == 255 ? 1 : seq + 1);
  nextSeq_ = uint8_t(seq == 255 ? 1 : seq + 1);
  pending_[seq] = {std::move(fn), now() + opt_.requestTimeout};
  send(type, seq, payload, len);
}

void BridgeCentral::sendDisplayIfDue(double t) {
  uint8_t p[TL_DISPLAY_SIZE];
  {
    std::lock_guard<std::mutex> l(m_);
    if (!displayDirty_ || t - displaySentAt_ < 0.25) return;
    tl_pack_display(p, sizeof p, &display_);
    displayDirty_ = false;
    // Leaving riding: the bridge cleared the menu then, so it goes again.
    if (sentScreen_ == TL_SCREEN_RIDING && display_.screen != TL_SCREEN_RIDING) menuDirty_ = haveMenu_;
    // Riding again: it dropped any choice of ways when the riding stopped.
    if (sentScreen_ != TL_SCREEN_RIDING && display_.screen == TL_SCREEN_RIDING) choiceDirty_ = haveChoice_;
    sentScreen_ = display_.screen;
  }
  displaySentAt_ = t;
  send(TL_DISPLAY, 0, p, sizeof p);
}

void BridgeCentral::sendMenuIfDue(double t) {
  uint8_t p[TL_MAX_PAYLOAD];
  size_t n;
  {
    std::lock_guard<std::mutex> l(m_);
    // Only after the DISPLAY it belongs with, and never while riding (the
    // bridge would drop it).
    if (!menuDirty_ || displayDirty_ || sentScreen_ < 0 || sentScreen_ == TL_SCREEN_RIDING) return;
    if (t - menuSentAt_ < 0.25) return;
    n = tl_pack_menu(p, sizeof p, &menu_);
    menuDirty_ = false;
  }
  menuSentAt_ = t;
  if (n) send(TL_MENU, 0, p, n);
}

void BridgeCentral::sendChoiceIfDue(double t) {
  uint8_t p[sizeof(tl_choice)];
  size_t n;
  {
    std::lock_guard<std::mutex> l(m_);
    // Only after a DISPLAY that says riding (the bridge would drop it).
    if (!choiceDirty_ || displayDirty_ || sentScreen_ != TL_SCREEN_RIDING) return;
    if (t - choiceSentAt_ < 0.25) return;
    n = tl_pack_choice(p, sizeof p, &choice_);
    choiceDirty_ = false;
  }
  choiceSentAt_ = t;
  if (n) send(TL_CHOICE, 0, p, n);
}

void BridgeCentral::armWill() {
  std::string uuid;
  Bytes value;
  {
    std::lock_guard<std::mutex> l(m_);
    uuid = willUuid_;
    value = willValue_;
    willDirty_ = false;
  }
  // An empty will clears it; the handle doesn't matter then.
  int h = uuid.empty() ? 0 : handleOf(uuid);
  if (h < 0) return log("last will: the trainer has no " + uuid);
  uint8_t p[1 + TL_MAX_WILL];
  size_t n = tl_pack_last_will(p, sizeof p, uint8_t(h), value.data(), value.size());
  if (!n) return log("last will too long");
  request(TL_LAST_WILL, p, n, [this](uint8_t st, const Bytes&) {
    if (st != TL_OK) log(std::string("last will refused: ") + statusName(st));
  });
}

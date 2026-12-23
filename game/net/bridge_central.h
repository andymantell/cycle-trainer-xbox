// The trainer as seen through the handlebar bridge: a BleCentral that
// speaks Trainer Link (protocol/SPEC.md) over TCP instead of Bluetooth.
//
// The bridge owns the Bluetooth link (scanning, connecting, reconnecting);
// this side only sees BRIDGE_STATE and GATT_TABLE. So, to FtmsTrainer:
//   - scan() reports the bridge's trainer whenever the bridge says it is
//     ready, with the services in its table as the advertised UUIDs;
//   - connect() succeeds once the bridge is ready with that trainer;
//   - onDisconnect() fires when the trainer leaves ready, or the TCP
//     connection to the bridge goes;
//   - read, write and subscribe go by the handle of the characteristic's
//     first entry in the table.
//
// It also carries what is the bridge's own: the rider's taps (onInput),
// what the bridge's screen shows (setDisplay) and the last will.
//
// One thread runs the socket and every callback, as BleCentral promises.
// Finding the bridge: the host given, else the one saved last time, else a
// UDP probe (SPEC.md, Discovery). It reconnects by itself.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ble.h"
#include "trainer_link.h"

class BridgeCentral : public BleCentral {
 public:
  struct Options {
    std::string host;           // the bridge's address; empty to look for it
    std::string savedHost;      // where it was last time, tried before probing
    int port = TL_TCP_PORT;
    bool discover = true;       // probe when there is no host to try
    std::string probeAddress = "255.255.255.255";
    int probePort = TL_UDP_PORT;
    std::string clientName = "xbox";
    double connectTimeout = 3;   // s for the TCP connection to open
    double requestTimeout = 5;   // s for a RESULT
    double trainerTimeout = 15;  // s connect() waits for the bridge to have the trainer ready
  };

  enum class Link {
    Idle,        // not started
    Searching,   // probing for a bridge
    Connecting,  // opening TCP
    Hello,       // waiting for HELLO_ACK
    Up,          // talking to the bridge
    Refused,     // the bridge doesn't speak our major version
  };

  // What the connection screen shows.
  struct Status {
    Link link = Link::Idle;
    std::string host;        // the bridge's address, once known: save it for next time
    std::string bridgeName;  // from HELLO_ACK
    int firmware[3] = {0, 0, 0};
    int trainerState = -1;   // tl_state, -1 before the first BRIDGE_STATE
    int rssi = 0;
    std::string trainerName, trainerAddress;
    int connections = 0;     // TCP connections made, for the log
  };

  explicit BridgeCentral(Options o);
  ~BridgeCentral() override;

  // From any thread.
  Status status() const;
  // The rider's taps on the bridge (tl_input), on the central's thread.
  // Menu events (1.1) carry the item and the menu's id; others have 0s.
  void onInput(std::function<void(const tl_input_event& e)> fn);
  // What the bridge's screen should show; sent on change, at most 4 a second.
  void setDisplay(const tl_display& d);
  // The bridge's menu (1.1), for when DISPLAY's screen isn't riding: sent
  // on change, at most 4 a second, always after the DISPLAY it goes with,
  // and again whenever the screen leaves riding (which clears it).
  void setMenu(const tl_menu& m);
  // The choice of ways on the bridge's arrows (1.3): sent on change, at most
  // 4 a second, only while DISPLAY's screen is riding, and again when it is
  // riding once more (the bridge forgets it in between).
  void setChoice(const tl_choice& c);
  // The write the bridge makes if this connection ends without clearing it.
  // Re-armed on each new connection and each time the trainer comes back.
  // An empty value clears it.
  void setLastWill(const std::string& charUuid, const Bytes& value);
  // Log lines since the last call.
  std::vector<std::string> takeLog();

  // BleCentral.
  bool start(std::string* err) override;
  void post(std::function<void()> fn) override;
  void every(int ms, std::function<void()> fn) override;
  double now() const override;
  void scan(bool on, std::function<void(const BleDevice&)> found) override;
  void connect(const std::string& address, Done done) override;
  void disconnect() override;
  void onDisconnect(std::function<void()> fn) override;
  bool has(const std::string& charUuid) const override;
  void read(const std::string& charUuid, std::function<void(bool ok, const Bytes&)> done) override;
  void write(const std::string& charUuid, const Bytes& value, Done done) override;
  void subscribe(const std::string& charUuid, std::function<void(const Bytes&)> onValue, Done done) override;
  void stop() override;

 private:
  struct Char {
    std::string service, uuid;  // lower-case 128-bit text
    uint8_t props = 0;
  };
  struct Pending {
    std::function<void(uint8_t status, const Bytes& value)> fn;
    double deadline;
  };
  struct Timer {
    int ms;
    std::function<void()> fn;
    double next;
  };

  void run();
  void step(double t);
  void manageLink(double t);
  void startConnect(const std::string& host, double t);
  void connectDone(double t);
  void readSocket(double t);
  void onFrame(uint8_t type, uint8_t seq, const uint8_t* p, size_t len, double t);
  void onBridgeState(const tl_bridge_state& s);
  void onTable(const uint8_t* p, size_t len);
  void trainerGone(const std::string& why);
  void closeLink(const std::string& why, double retryAfter);
  void send(uint8_t type, uint8_t seq, const uint8_t* payload, size_t len);
  void request(uint8_t type, const uint8_t* payload, size_t len, std::function<void(uint8_t, const Bytes&)> fn);
  void sendDisplayIfDue(double t);
  void sendMenuIfDue(double t);
  void sendChoiceIfDue(double t);
  void armWill();
  void reportTrainer();
  int handleOf(const std::string& charUuid) const;
  bool onLoop() const { return std::this_thread::get_id() == loopId_; }
  void log(const std::string& s);
  void probe(double t);

  Options opt_;
  std::thread thread_;
  std::thread::id loopId_;
  std::atomic<bool> running_{false};

  mutable std::mutex m_;  // guards everything below that other threads touch
  std::deque<std::function<void()>> posted_;
  Status status_;
  std::vector<Char> table_;
  bool trainerReady_ = false;
  tl_display display_{};
  bool haveDisplay_ = false, displayDirty_ = false;
  tl_menu menu_{};
  bool haveMenu_ = false, menuDirty_ = false;
  tl_choice choice_{};
  bool haveChoice_ = false, choiceDirty_ = false;  // have: one has been open
  int sentScreen_ = -1;  // the screen in the last DISPLAY sent
  std::string willUuid_;
  Bytes willValue_;
  bool willDirty_ = false;
  std::vector<std::string> log_;

  // The loop's own.
  std::vector<Timer> timers_;
  intptr_t sock_ = -1, udp_ = -1;
  bool connecting_ = false;
  double connectStarted_ = 0, retryAt_ = 0, lastSent_ = 0, lastHeard_ = 0, lastProbe_ = -1e9, displaySentAt_ = -1e9, menuSentAt_ = -1e9, choiceSentAt_ = -1e9;
  std::string host_;  // the host being tried or talked to
  std::string knownHost_;  // the last bridge that answered HELLO (or the saved one)
  double nextKnownTry_ = 0;
  std::vector<uint8_t> in_;
  uint8_t nextSeq_ = 1;
  std::map<uint8_t, Pending> pending_;
  std::map<int, std::function<void(const Bytes&)>> subs_;  // by handle
  std::function<void(const BleDevice&)> found_;
  std::function<void()> onDisconnect_;
  std::function<void(const tl_input_event&)> onInput_;
  bool gameConnected_ = false;  // connect() succeeded and no drop since
  std::string wantAddress_;
  Done connectDone_;
  double connectDeadline_ = 0;
};

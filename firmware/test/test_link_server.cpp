// The link server against the simulated trainer, frame by frame, with no
// sockets. The socket-level conformance run is tools/fakegame.py --check
// against bridge_sim (see firmware/README.md).
#include <stdio.h>
#include <string.h>

#include <vector>

#include "check.h"
#include "fake_trainer.h"
#include "link_server.h"

using namespace bridge;

namespace {

struct Frame {
  uint8_t type, seq;
  std::vector<uint8_t> p;
};

class CaptureSink : public Sink {
 public:
  std::vector<uint8_t> bytes;
  bool closed = false;
  void send(const uint8_t* d, size_t n) override { bytes.insert(bytes.end(), d, d + n); }
  void close() override { closed = true; }
  // Takes every whole frame sent so far.
  std::vector<Frame> take() {
    std::vector<Frame> out;
    size_t at = 0;
    for (;;) {
      uint8_t type, seq;
      const uint8_t* p;
      size_t len;
      int got = tl_next(bytes.data() + at, bytes.size() - at, &type, &seq, &p, &len);
      if (got <= 0) break;
      out.push_back(Frame{type, seq, std::vector<uint8_t>(p, p + len)});
      at += (size_t)got;
    }
    bytes.erase(bytes.begin(), bytes.begin() + (long)at);
    return out;
  }
};

struct Rig {
  FakeTrainer trainer;
  CaptureSink sink;
  LinkServer link{trainer, sink, "Test bridge", Firmware{1, 2, 3}};
  uint32_t now = 1000;
  uint8_t seq = 0;

  Rig(bool async = false) {
    trainer.async = async;
    trainer.attach(&link);
    link.connected(now);
  }
  void send(uint8_t type, const std::vector<uint8_t>& p, uint8_t s = 0) {
    uint8_t buf[TL_HEADER + TL_MAX_PAYLOAD];
    size_t n = tl_frame(buf, sizeof buf, type, s, p.data(), p.size());
    link.received(buf, n, now);
  }
  uint8_t request(uint8_t type, const std::vector<uint8_t>& p) {
    seq = (uint8_t)(seq % 255 + 1);
    send(type, p, seq);
    return seq;
  }
  void hello(uint8_t major = TL_MAJOR) {
    uint8_t p[64];
    size_t n = tl_pack_hello(p, sizeof p, "test game");
    p[0] = major;
    send(TL_HELLO, std::vector<uint8_t>(p, p + n));
  }
  void advance(uint32_t ms) {  // time passes in 10 ms steps, the game talking all along
    for (uint32_t t = 0; t < ms; t += 10) {
      now += 10;
      trainer.step(now);
      link.tick(now);
    }
  }
  // The RESULT for seq among frames, or status 0xFF if none.
  static Frame result(const std::vector<Frame>& fs, uint8_t s) {
    for (auto& f : fs)
      if (f.type == TL_RESULT && f.seq == s) return f;
    return Frame{0, 0, {0xFF}};
  }
  static int count(const std::vector<Frame>& fs, uint8_t type) {
    int n = 0;
    for (auto& f : fs) n += f.type == type;
    return n;
  }
};

TEST(refuses_another_major) {
  Rig r;
  r.hello(TL_MAJOR + 1);
  auto fs = r.sink.take();
  CHECK_EQ(fs.size(), 1);
  CHECK_EQ(fs[0].type, TL_HELLO_ACK);
  CHECK_EQ(fs[0].p[2], TL_HELLO_BAD_MAJOR);
  CHECK(r.sink.closed);
  CHECK(!r.link.has_client());
}

TEST(hello_then_state_and_table) {
  Rig r;
  r.request(TL_READ, {0});  // before HELLO: ignored
  CHECK(r.sink.take().empty());
  r.hello();
  auto fs = r.sink.take();
  CHECK_EQ(fs.size(), 3);
  tl_hello_ack ack;
  CHECK(tl_parse_hello_ack(fs[0].p.data(), fs[0].p.size(), &ack));
  CHECK_EQ(ack.status, TL_HELLO_OK);
  CHECK_EQ(ack.fw[0], 1);
  CHECK_EQ(ack.fw[2], 3);
  CHECK(strcmp(ack.name, "Test bridge") == 0);
  CHECK_EQ(fs[1].type, TL_BRIDGE_STATE);
  CHECK_EQ(fs[1].p[0], TL_READY);
  CHECK_EQ(fs[2].type, TL_GATT_TABLE);
  CHECK_EQ(fs[2].p[0], FakeTrainer::kCount);
  CHECK(r.link.game_ready());
  CHECK(strcmp(r.link.game_name(), "test game") == 0);
}

TEST(requests_are_checked) {
  Rig r;
  r.hello();
  r.sink.take();
  uint8_t a = r.request(TL_READ, {FakeTrainer::kFeature});
  uint8_t b = r.request(TL_READ, {200});
  uint8_t c = r.request(TL_READ, {FakeTrainer::kBike});
  uint8_t d = r.request(TL_SUBSCRIBE, {FakeTrainer::kFeature, 1});
  uint8_t e = r.request(TL_WRITE, {FakeTrainer::kFeature, 1, 0});
  uint8_t f = r.request(TL_READ, {});
  uint8_t g = r.request(TL_SUBSCRIBE, {FakeTrainer::kBike});
  auto fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, a).p[0], TL_OK);
  CHECK_EQ(Rig::result(fs, a).p.size(), 9);  // status and 8 bytes of features
  CHECK_EQ(Rig::result(fs, b).p[0], TL_BAD_HANDLE);
  CHECK_EQ(Rig::result(fs, c).p[0], TL_NOT_SUPPORTED);
  CHECK_EQ(Rig::result(fs, d).p[0], TL_NOT_SUPPORTED);
  CHECK_EQ(Rig::result(fs, e).p[0], TL_NOT_SUPPORTED);
  CHECK_EQ(Rig::result(fs, f).p[0], TL_MALFORMED);
  CHECK_EQ(Rig::result(fs, g).p[0], TL_MALFORMED);
}

TEST(notify_only_what_the_game_subscribed) {
  Rig r(true);
  r.hello();
  r.advance(500);
  auto fs = r.sink.take();
  CHECK_EQ(Rig::count(fs, TL_NOTIFY), 0);
  CHECK(r.trainer.notifying(FakeTrainer::kBike));  // on for the screen all along

  uint8_t s = r.request(TL_SUBSCRIBE, {FakeTrainer::kBike, 1});
  r.advance(500);
  fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], TL_OK);
  int bikes = 0;
  for (auto& f : fs) bikes += f.type == TL_NOTIFY && f.p[0] == FakeTrainer::kBike;
  CHECK(bikes >= 3);

  s = r.request(TL_SUBSCRIBE, {FakeTrainer::kBike, 0});
  r.advance(500);
  fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], TL_OK);
  CHECK_EQ(Rig::count(fs, TL_NOTIFY), 0);
  CHECK(r.trainer.notifying(FakeTrainer::kBike));  // the screen still wants it
}

TEST(control_point_answer_follows_the_write) {
  Rig r(true);
  r.hello();
  r.request(TL_SUBSCRIBE, {FakeTrainer::kControl, 1});
  uint8_t w = r.request(TL_WRITE, {FakeTrainer::kControl, 1, 0x00});
  r.advance(50);
  auto fs = r.sink.take();
  size_t result_at = 0, notify_at = 0;
  for (size_t i = 0; i < fs.size(); i++) {
    if (fs[i].type == TL_RESULT && fs[i].seq == w) result_at = i;
    if (fs[i].type == TL_NOTIFY && fs[i].p[0] == FakeTrainer::kControl) notify_at = i;
  }
  CHECK(result_at > 0);
  CHECK(notify_at > result_at);
  CHECK(fs[notify_at].p == (std::vector<uint8_t>{FakeTrainer::kControl, 0x80, 0x00, 0x01}));
}

TEST(subscriptions_end_with_the_connection) {
  Rig r(true);
  r.hello();
  r.request(TL_SUBSCRIBE, {FakeTrainer::kCp, 1});
  r.request(TL_SUBSCRIBE, {FakeTrainer::kBike, 1});
  r.advance(50);
  CHECK(r.trainer.notifying(FakeTrainer::kCp));
  r.link.disconnected();
  r.advance(50);
  CHECK(!r.trainer.notifying(FakeTrainer::kCp));   // nobody wants it now
  CHECK(r.trainer.notifying(FakeTrainer::kBike));  // the screen does
  CHECK(!r.link.subscribed(FakeTrainer::kBike));
}

TEST(last_will_is_carried_out) {
  Rig r(true);
  r.hello();
  uint8_t s = r.request(TL_LAST_WILL, {FakeTrainer::kControl, 0x01});
  auto fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], TL_OK);
  CHECK(r.link.has_will());
  r.trainer.writes.clear();
  r.link.disconnected();
  r.advance(50);
  CHECK_EQ(r.trainer.writes.size(), 1);
  CHECK(r.trainer.writes.size() == 1 && r.trainer.writes[0].first == FakeTrainer::kControl &&
        r.trainer.writes[0].second == std::vector<uint8_t>{0x01});
  CHECK(!r.link.has_will());
}

TEST(last_will_rules) {
  Rig r;
  r.hello();
  r.sink.take();
  std::vector<uint8_t> long_will(1 + TL_MAX_WILL + 1, 0);
  long_will[0] = FakeTrainer::kControl;
  uint8_t a = r.request(TL_LAST_WILL, long_will);
  uint8_t b = r.request(TL_LAST_WILL, {FakeTrainer::kBike, 1});  // can't be written
  uint8_t c = r.request(TL_LAST_WILL, {FakeTrainer::kControl, 0x01});
  uint8_t d = r.request(TL_LAST_WILL, {FakeTrainer::kControl});  // clears it
  auto fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, a).p[0], TL_MALFORMED);
  CHECK_EQ(Rig::result(fs, b).p[0], TL_NOT_SUPPORTED);
  CHECK_EQ(Rig::result(fs, c).p[0], TL_OK);
  CHECK_EQ(Rig::result(fs, d).p[0], TL_OK);
  CHECK(!r.link.has_will());
  r.trainer.writes.clear();
  r.link.disconnected();
  CHECK(r.trainer.writes.empty());

  // A will is void once the trainer drops.
  Rig q;
  q.hello();
  q.request(TL_LAST_WILL, {FakeTrainer::kControl, 0x01});
  q.trainer.drop(q.now, 100);
  q.advance(200);
  CHECK(!q.link.has_will());
  q.trainer.writes.clear();
  q.link.disconnected();
  CHECK(q.trainer.writes.empty());
}

TEST(queue_overflow_answers_timeout) {
  Rig r(true);  // replies wait for step(), which never comes here
  r.hello();
  r.sink.take();
  std::vector<uint8_t> seqs;
  for (int i = 0; i < 10; i++) seqs.push_back(r.request(TL_READ, {FakeTrainer::kFeature}));
  auto fs = r.sink.take();
  CHECK_EQ(Rig::count(fs, TL_RESULT), 2);  // 8 held, the 9th and 10th refused
  CHECK_EQ(Rig::result(fs, seqs[8]).p[0], TL_TIMEOUT);
  CHECK_EQ(Rig::result(fs, seqs[9]).p[0], TL_TIMEOUT);
  r.advance(100);
  fs = r.sink.take();
  CHECK_EQ(Rig::count(fs, TL_RESULT), 8);
  for (int i = 0; i < 8; i++) CHECK_EQ(Rig::result(fs, seqs[i]).p[0], TL_OK);
}

// A trainer that never answers.
class DeafTrainer : public FakeTrainer {
 public:
  void read(uint32_t, uint8_t) override {}
};

TEST(operation_timeout) {
  DeafTrainer t;
  CaptureSink sink;
  LinkServer link(t, sink, "b", Firmware{0, 0, 1});
  t.attach(&link);
  link.connected(1000);
  uint8_t buf[64];
  uint8_t p[40];
  size_t n = tl_pack_hello(p, sizeof p, "g");
  link.received(buf, tl_frame(buf, sizeof buf, TL_HELLO, 0, p, n), 1000);
  uint8_t req[1] = {FakeTrainer::kFeature};
  link.received(buf, tl_frame(buf, sizeof buf, TL_READ, 9, req, 1), 1000);
  link.received(buf, tl_frame(buf, sizeof buf, TL_READ, 10, req, 1), 1000);
  sink.take();
  for (uint32_t now = 1000; now < 1000 + LinkServer::kOpTimeoutMs + 50; now += 10) {
    uint8_t ping[8];
    link.received(ping, tl_frame(ping, sizeof ping, TL_PONG, 0, nullptr, 0), now);  // keep the link alive
    link.tick(now);
  }
  auto fs = sink.take();
  CHECK_EQ(Rig::result(fs, 9).p[0], TL_TIMEOUT);
  CHECK_EQ(Rig::result(fs, 10).p[0], 0xFF);  // still waiting its turn
  link.done(1, TL_OK, nullptr, 0);         // the first one's answer, too late
  CHECK(Rig::count(sink.take(), TL_RESULT) == 0);
}

TEST(trainer_drop_and_return) {
  Rig r(true);
  r.hello();
  r.request(TL_SUBSCRIBE, {FakeTrainer::kBike, 1});
  r.advance(50);
  uint8_t s = r.request(TL_READ, {FakeTrainer::kFeature});  // queued when the trainer goes
  r.trainer.drop(r.now, 1000);
  auto fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], TL_NOT_READY);
  CHECK(fs.back().type == TL_BRIDGE_STATE && fs.back().p[0] == TL_SCANNING);
  CHECK(!r.link.subscribed(FakeTrainer::kBike));
  s = r.request(TL_READ, {FakeTrainer::kFeature});
  fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], TL_NOT_READY);

  r.advance(1100);
  fs = r.sink.take();
  std::vector<uint8_t> states;
  for (auto& f : fs)
    if (f.type == TL_BRIDGE_STATE) states.push_back(f.p[0]);
  CHECK(states == (std::vector<uint8_t>{TL_CONNECTING, TL_DISCOVERING, TL_READY}));
  CHECK_EQ(Rig::count(fs, TL_GATT_TABLE), 1);
  CHECK_EQ(Rig::count(fs, TL_NOTIFY), 0);  // subscriptions did not survive
}

TEST(ping_and_silence) {
  Rig r;
  r.hello();
  r.sink.take();
  r.now += 1000;
  r.link.tick(r.now);
  auto fs = r.sink.take();
  CHECK_EQ(fs.size(), 1);
  CHECK(fs.size() == 1 && fs[0].type == TL_PING && fs[0].seq != 0);
  r.send(TL_PING, {}, 42);
  fs = r.sink.take();
  CHECK(fs.size() == 1 && fs[0].type == TL_PONG && fs[0].seq == 42);
  r.now += TL_DEAD_AFTER_MS + 1;
  r.link.tick(r.now);
  CHECK(r.sink.closed);
  CHECK(!r.link.has_client());
}

TEST(oversized_length_closes) {
  Rig r;
  r.hello();
  uint8_t bad[4] = {0x01, 0x08, TL_PING, 0};  // 2049 bytes
  r.link.received(bad, 4, r.now);
  CHECK(r.sink.closed);
}

TEST(frames_split_and_joined) {
  Rig r;
  uint8_t buf[256], p[64];
  size_t n = tl_frame(buf, sizeof buf, TL_HELLO, 0, p, tl_pack_hello(p, sizeof p, "split"));
  uint8_t ping[8];
  size_t m = tl_frame(ping, sizeof ping, TL_PING, 7, nullptr, 0);
  memcpy(buf + n, ping, m);
  memcpy(buf + n + m, ping, m);
  for (size_t i = 0; i < n + 2 * m; i++) r.link.received(buf + i, 1, r.now);  // a byte at a time
  auto fs = r.sink.take();
  CHECK_EQ(Rig::count(fs, TL_HELLO_ACK), 1);
  CHECK_EQ(Rig::count(fs, TL_PONG), 2);
  CHECK(strcmp(r.link.game_name(), "split") == 0);
}

TEST(unknown_types_are_skipped) {
  Rig r;
  r.hello();
  r.sink.take();
  r.send(0x7E, {1, 2, 3});
  r.send(TL_PING, {}, 5);
  auto fs = r.sink.take();
  CHECK(fs.size() == 1 && fs[0].type == TL_PONG);
  CHECK(!r.sink.closed);
}

TEST(display_and_input) {
  Rig r;
  CHECK(!r.link.input(TL_SHIFT_UP));  // no game yet
  r.hello();
  r.sink.take();
  tl_display d{TL_SCREEN_RIDING, 7, 12, TL_MODE_HILLS, 0, 35, 61, 1234};
  uint8_t p[TL_DISPLAY_SIZE];
  tl_pack_display(p, sizeof p, &d);
  r.send(TL_DISPLAY, std::vector<uint8_t>(p, p + sizeof p));
  CHECK(r.link.has_display());
  CHECK_EQ(r.link.display().gear, 7);
  CHECK_EQ(r.link.display().grade_tenths, 35);
  CHECK_EQ(r.link.display_count(), 1);
  CHECK(r.link.input(TL_SHIFT_UP));
  CHECK(r.link.input(TL_PAUSE));
  auto fs = r.sink.take();
  CHECK_EQ(fs.size(), 2);
  CHECK(fs[0].type == TL_INPUT && fs[0].p[0] == TL_SHIFT_UP && fs[0].seq == 0);
  CHECK(fs[1].p[0] == TL_PAUSE && fs[1].p[1] == (uint8_t)(fs[0].p[1] + 1));
  r.link.disconnected();
  CHECK(!r.link.has_display());  // a new game starts blank
}

std::vector<uint8_t> packed_menu(uint8_t id, const char* title) {
  static tl_menu m;
  m = tl_menu{};
  m.id = id;
  m.layout = TL_MENU_LIST;
  m.count = 2;
  m.selected = 1;
  snprintf(m.title, sizeof m.title, "%s", title);
  strcpy(m.items[0].label, "Climb");
  strcpy(m.items[1].label, "Rolling");
  strcpy(m.items[1].detail, "45 min");
  uint8_t p[TL_MAX_PAYLOAD];
  size_t n = tl_pack_menu(p, sizeof p, &m);
  return std::vector<uint8_t>(p, p + n);
}
std::vector<uint8_t> packed_display(uint8_t screen) {
  tl_display d{};
  d.screen = screen;
  uint8_t p[TL_DISPLAY_SIZE];
  tl_pack_display(p, sizeof p, &d);
  return std::vector<uint8_t>(p, p + sizeof p);
}

TEST(menu_and_menu_events) {
  Rig r;
  r.hello();
  r.sink.take();
  CHECK(!r.link.menu_input(TL_MENU_CHOOSE, 1));  // no menu to answer yet
  CHECK(r.sink.take().empty());

  r.send(TL_DISPLAY, packed_display(TL_SCREEN_MENU));
  r.send(TL_MENU, packed_menu(3, "Choose a workout"));
  CHECK(r.link.has_menu());
  CHECK_EQ(r.link.menu().id, 3);
  CHECK_EQ(r.link.menu().count, 2);
  CHECK(strcmp(r.link.menu().title, "Choose a workout") == 0);
  CHECK(strcmp(r.link.menu().items[1].detail, "45 min") == 0);

  CHECK(r.link.menu_input(TL_MENU_CHOOSE, 1));
  CHECK(r.link.input(TL_SHIFT_UP));
  auto fs = r.sink.take();
  CHECK_EQ(fs.size(), 2);
  CHECK(fs[0].type == TL_INPUT && fs[0].p == (std::vector<uint8_t>{TL_MENU_CHOOSE, fs[0].p[1], 1, 3}));
  CHECK(fs[1].p.size() == 2 && fs[1].p[1] == (uint8_t)(fs[0].p[1] + 1));  // a shift keeps the two-byte form

  // A menu that doesn't parse leaves the last one alone.
  std::vector<uint8_t> bad = packed_menu(4, "Bad");
  bad.resize(bad.size() - 3);
  r.send(TL_MENU, bad);
  CHECK_EQ(r.link.menu().id, 3);

  // Riding clears it, and a menu sent while riding is ignored.
  r.send(TL_DISPLAY, packed_display(TL_SCREEN_RIDING));
  CHECK(!r.link.has_menu());
  r.send(TL_MENU, packed_menu(5, "Ignored"));
  CHECK(!r.link.has_menu());
  CHECK(!r.link.menu_input(TL_MENU_BACK, 0));

  // Paused: none unless the game sends one after.
  r.send(TL_DISPLAY, packed_display(TL_SCREEN_PAUSED));
  CHECK(!r.link.has_menu());
  r.send(TL_MENU, packed_menu(6, "End the ride?"));
  CHECK(r.link.has_menu());
  CHECK(r.link.menu_input(TL_MENU_BACK, 0));
  fs = r.sink.take();
  CHECK(fs.size() == 1 && fs[0].p[0] == TL_MENU_BACK && fs[0].p[3] == 6);

  r.link.disconnected();  // a new game starts with no menu
  CHECK(!r.link.has_menu());
}

std::vector<uint8_t> packed_choice(uint8_t id, uint8_t flags) {
  tl_choice c{};
  c.id = id;
  c.flags = flags;
  c.current = TL_SIDE_RIGHT;
  strcpy(c.title, "Fork ahead");
  strcpy(c.left, "Up");
  strcpy(c.right, "Along");
  uint8_t p[sizeof c];
  return std::vector<uint8_t>(p, p + tl_pack_choice(p, sizeof p, &c));
}

TEST(choice_and_picks) {
  Rig r;
  r.hello();
  r.send(TL_CHOICE, packed_choice(6, TL_CHOICE_OPEN));  // not riding: ignored
  CHECK(!r.link.has_choice());
  r.send(TL_DISPLAY, packed_display(TL_SCREEN_RIDING));
  r.sink.take();
  CHECK(!r.link.choice_input(TL_SIDE_LEFT));
  r.send(TL_CHOICE, packed_choice(7, TL_CHOICE_OPEN));
  CHECK(r.link.has_choice() && r.link.choice().id == 7 && strcmp(r.link.choice().left, "Up") == 0);
  CHECK(r.link.choice_input(TL_SIDE_LEFT));
  auto fs = r.sink.take();
  CHECK(fs.size() == 1 && fs[0].type == TL_INPUT &&
        fs[0].p == (std::vector<uint8_t>{TL_CHOICE_PICK, fs[0].p[1], TL_SIDE_LEFT, 7}));

  std::vector<uint8_t> bad = packed_choice(8, 0);
  bad.resize(bad.size() - 2);
  r.send(TL_CHOICE, bad);  // doesn't parse: the last one stays
  CHECK(r.link.has_choice() && r.link.choice().id == 7);
  r.send(TL_DISPLAY, packed_display(TL_SCREEN_RIDING));  // as does riding on
  CHECK(r.link.has_choice());

  r.send(TL_CHOICE, packed_choice(7, 0));  // gone
  CHECK(!r.link.has_choice() && !r.link.choice_input(TL_SIDE_RIGHT));
  r.send(TL_CHOICE, packed_choice(9, TL_CHOICE_OPEN));
  r.send(TL_DISPLAY, packed_display(TL_SCREEN_PAUSED));  // a pause takes it down
  CHECK(!r.link.has_choice());
  r.send(TL_DISPLAY, packed_display(TL_SCREEN_RIDING));
  r.send(TL_CHOICE, packed_choice(9, TL_CHOICE_OPEN));
  r.link.disconnected();
  CHECK(!r.link.has_choice());
}

TEST(new_client_gets_nothing_of_the_old) {
  Rig r(true);
  r.hello();
  uint8_t s = r.request(TL_READ, {FakeTrainer::kFeature});
  r.link.disconnected();
  r.sink.take();
  r.link.connected(r.now);
  r.hello();
  r.advance(50);
  auto fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], 0xFF);
  CHECK_EQ(Rig::count(fs, TL_HELLO_ACK), 1);
}

TEST(released_trainer) {
  Rig r;
  r.hello();
  r.sink.take();
  r.trainer.release();
  auto fs = r.sink.take();
  CHECK(fs.size() == 1 && fs[0].p[0] == TL_RELEASED);
  uint8_t s = r.request(TL_WRITE, {FakeTrainer::kControl, 1, 0});
  fs = r.sink.take();
  CHECK_EQ(Rig::result(fs, s).p[0], TL_NOT_READY);
}

}  // namespace

int main() {
  RUN(refuses_another_major);
  RUN(hello_then_state_and_table);
  RUN(requests_are_checked);
  RUN(notify_only_what_the_game_subscribed);
  RUN(control_point_answer_follows_the_write);
  RUN(subscriptions_end_with_the_connection);
  RUN(last_will_is_carried_out);
  RUN(last_will_rules);
  RUN(queue_overflow_answers_timeout);
  RUN(operation_timeout);
  RUN(trainer_drop_and_return);
  RUN(ping_and_silence);
  RUN(oversized_length_closes);
  RUN(frames_split_and_joined);
  RUN(unknown_types_are_skipped);
  RUN(display_and_input);
  RUN(menu_and_menu_events);
  RUN(choice_and_picks);
  RUN(new_client_gets_nothing_of_the_old);
  RUN(released_trainer);
  return report();
}

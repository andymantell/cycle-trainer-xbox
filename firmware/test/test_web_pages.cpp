// The bridge's web pages (web_pages.h): what each answers, and the FORM
// each sends the game.
#include <string.h>

#include <string>
#include <vector>

#include "check.h"
#include "fake_trainer.h"
#include "link_server.h"
#include "web_pages.h"

using namespace bridge;

namespace {

class CaptureSink : public Sink {
 public:
  std::vector<uint8_t> bytes;
  void send(const uint8_t* d, size_t n) override { bytes.insert(bytes.end(), d, d + n); }
  void close() override {}
  // The last FORM sent, if any.
  bool last_form(tl_form* f) {
    size_t at = 0;
    bool got = false;
    for (;;) {
      uint8_t type, seq;
      const uint8_t* p;
      size_t len;
      int n = tl_next(bytes.data() + at, bytes.size() - at, &type, &seq, &p, &len);
      if (n <= 0) break;
      if (type == TL_FORM) got = tl_parse_form(p, len, f);
      at += (size_t)n;
    }
    bytes.clear();
    return got;
  }
};

struct Rig {
  FakeTrainer trainer;
  CaptureSink sink;
  LinkServer link{trainer, sink, "Test bridge", Firmware{1, 2, 3}};
  Rig(bool game) {
    trainer.attach(&link);
    if (!game) return;
    link.connected(1000);
    uint8_t p[64], buf[128];
    size_t n = tl_pack_hello(p, sizeof p, "xbox");
    size_t f = tl_frame(buf, sizeof buf, TL_HELLO, 0, p, n);
    link.received(buf, f, 1000);
    sink.bytes.clear();
  }
};

WebRequest get(const char* path, std::vector<std::pair<std::string, std::string>> params = {}) {
  WebRequest r;
  r.path = path;
  r.params = std::move(params);
  return r;
}

bool has(const WebReply& r, const char* text) { return r.body.find(text) != std::string::npos; }

}  // namespace

TEST(home_and_not_found) {
  Rig r(true);
  WebReply home = answer(get("/"), r.link);
  CHECK_EQ(home.status, 200);
  CHECK(has(home, "connected (xbox)"));
  CHECK(has(home, "href=\"/strava\""));
  CHECK_EQ(answer(get("/nope"), r.link).status, 404);
}

TEST(strava_app_goes_to_the_game) {
  Rig r(true);
  WebReply form = answer(get("/strava"), r.link);
  CHECK(has(form, "name=\"client_secret\""));
  CHECK(has(form, "andymantell.github.io"));
  WebRequest post = get("/strava", {{"client_id", "12345"}, {"client_secret", "0123456789abcdef0123456789abcdef01234567"}});
  post.post = true;
  WebReply done = answer(post, r.link);
  CHECK_EQ(done.status, 200);
  tl_form f;
  CHECK(r.sink.last_form(&f));
  CHECK_EQ(f.kind, TL_FORM_STRAVA_APP);
  CHECK_EQ(f.count, 2);
  CHECK(strcmp(f.fields[0], "12345") == 0);
  CHECK(strcmp(f.fields[1], "0123456789abcdef0123456789abcdef01234567") == 0);
  CHECK(!has(done, "0123456789abcdef"));  // the secret isn't shown back

  WebRequest half = get("/strava", {{"client_id", "12345"}});
  half.post = true;
  CHECK_EQ(answer(half, r.link).status, 400);
  CHECK(!r.sink.last_form(&f));
}

TEST(sign_in_goes_to_the_game) {
  Rig r(true);
  WebReply ok = answer(get("/strava/return", {{"state", "192.168.0.14.k3x9"},
                                              {"code", "4b1c0a7e9d2f3a6b8c5e1d0f7a9b2c4e6d8f0a1b"},
                                              {"scope", "read,activity:write"}}),
                       r.link);
  CHECK_EQ(ok.status, 200);
  CHECK(has(ok, "Look at the TV"));
  tl_form f;
  CHECK(r.sink.last_form(&f));
  CHECK_EQ(f.kind, TL_FORM_STRAVA_SIGN_IN);
  CHECK_EQ(f.count, 4);
  CHECK(strcmp(f.fields[0], "4b1c0a7e9d2f3a6b8c5e1d0f7a9b2c4e6d8f0a1b") == 0);
  CHECK(strcmp(f.fields[1], "192.168.0.14.k3x9") == 0);
  CHECK(strcmp(f.fields[2], "read,activity:write") == 0);
  CHECK(f.fields[3][0] == 0);

  WebReply no = answer(get("/strava/return", {{"state", "s"}, {"error", "access_denied<b>"}}), r.link);
  CHECK(has(no, "access_denied&lt;b&gt;"));
  CHECK(r.sink.last_form(&f) && strcmp(f.fields[3], "access_denied<b>") == 0);

  CHECK_EQ(answer(get("/strava/return"), r.link).status, 400);
  CHECK(!r.sink.last_form(&f));
  CHECK_EQ(answer(get("/strava/return", {{"code", std::string(300, 'x')}}), r.link).status, 400);
}

TEST(no_game_no_form) {
  Rig r(false);
  WebReply w = answer(get("/strava/return", {{"code", "abc"}, {"state", "s"}}), r.link);
  CHECK_EQ(w.status, 503);
  CHECK(has(w, "isn't connected"));
  CHECK(has(answer(get("/"), r.link), "not connected"));
}

int main() {
  RUN(home_and_not_found);
  RUN(strava_app_goes_to_the_game);
  RUN(sign_in_goes_to_the_game);
  RUN(no_game_no_form);
  return report();
}

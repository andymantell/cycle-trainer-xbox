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
  RideStore rides;
  WebReply home = answer(get("/"), r.link, rides);
  CHECK_EQ(home.status, 200);
  CHECK(has(home, "connected (xbox)"));
  CHECK(has(home, "href=\"/ride\""));
  CHECK_EQ(answer(get("/nope"), r.link, rides).status, 404);
  CHECK_EQ(answer(get("/strava"), r.link, rides).status, 404);
}

TEST(store_keeps_the_newest_rides) {
  RideStore s;
  auto put = [&](const char* id, RideStore::Kind k, const std::string& bytes, const char* title = "") {
    if (!s.begin(id, k, bytes.size(), title)) return false;
    size_t half = bytes.size() / 2;
    return s.append((const uint8_t*)bytes.data(), half) &&
           s.append((const uint8_t*)bytes.data() + half, bytes.size() - half) && s.finish();
  };
  CHECK(put("1000", RideStore::Fit, "fit one", "Ride one"));
  CHECK(put("1000", RideStore::Picture, "jpeg one"));
  CHECK_EQ(s.rides().size(), 1);
  CHECK(s.rides()[0].title == "Ride one");  // the picture's upload kept the title
  CHECK_EQ(s.rides()[0].files[RideStore::Picture].size, 8);
  CHECK(put("2000", RideStore::Fit, "two"));
  CHECK(put("3000", RideStore::Fit, "three"));
  CHECK(put("4000", RideStore::Fit, "four"));
  CHECK_EQ(s.rides().size(), RideStore::kMaxRides);
  CHECK(s.rides()[0].id == "4000");
  CHECK(!s.find("1000"));  // the oldest went
  CHECK(put("3000", RideStore::Picture, "pic three"));
  CHECK(s.rides()[0].id == "3000" && s.rides()[0].files[RideStore::Fit].size == 5);  // sent again: to the front

  CHECK(!s.begin("12ab", RideStore::Fit, 4, ""));  // ids are digits
  CHECK(!s.begin("5000", RideStore::Fit, RideStore::kMaxFile + 1, ""));
  CHECK(s.begin("5000", RideStore::Fit, 4, ""));
  CHECK(!s.append((const uint8_t*)"toolong", 7));  // more than it said
  CHECK(s.begin("5000", RideStore::Fit, 4, ""));
  CHECK(s.append((const uint8_t*)"ab", 2));
  CHECK(!s.finish());  // short
  CHECK(!s.find("5000"));
}

TEST(ride_page_and_files) {
  Rig r(true);
  RideStore rides;
  CHECK(has(answer(get("/ride"), r.link, rides), "No rides yet"));
  rides.begin("1733330000", RideStore::Fit, 5, "Rolling <hills>, 24.3 km");
  rides.append((const uint8_t*)"\x0e\x10" "FIT", 5);
  rides.finish();
  WebReply page = answer(get("/ride"), r.link, rides);
  CHECK_EQ(page.status, 200);
  CHECK(has(page, "Rolling &lt;hills&gt;, 24.3 km"));
  CHECK(has(page, "href=\"/ride/1733330000.fit\" download=\"ride-1733330000.fit\""));
  CHECK(has(page, "https://www.strava.com/upload/select"));
  CHECK(!has(page, ".jpg"));  // no picture sent
  WebReply fit = answer(get("/ride/1733330000.fit"), r.link, rides);
  CHECK_EQ(fit.status, 200);
  CHECK_EQ(fit.size, 5);
  CHECK(fit.data && memcmp(fit.data, "\x0e\x10" "FIT", 5) == 0);
  CHECK(fit.filename == "ride-1733330000.fit");
  CHECK_EQ(answer(get("/ride/1733330000.jpg"), r.link, rides).status, 404);
  CHECK_EQ(answer(get("/ride/99.fit"), r.link, rides).status, 404);
  CHECK_EQ(answer(get("/ride/../x.fit"), r.link, rides).status, 404);

  std::string id;
  RideStore::Kind k;
  CHECK(ride_file_path("/ride/42.jpg", &id, &k) && id == "42" && k == RideStore::Picture);
  CHECK(!ride_file_path("/ride/42.png", &id, &k));
  CHECK(!ride_file_path("/ride/.fit", &id, &k));
  CHECK_EQ(upload_reply(false, "no room").status, 400);
}

int main() {
  RUN(home_and_not_found);
  RUN(store_keeps_the_newest_rides);
  RUN(ride_page_and_files);
  return report();
}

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
  RideStore rides, none;
  WebReply home = answer(get("/"), r.link, rides, none);
  CHECK_EQ(home.status, 200);
  CHECK(has(home, "connected (xbox)"));
  CHECK(has(home, "href=\"/ride\""));
  CHECK(has(home, "href=\"/perf\""));
  CHECK_EQ(answer(get("/nope"), r.link, rides, none).status, 404);
  CHECK_EQ(answer(get("/strava"), r.link, rides, none).status, 404);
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
  RideStore rides, none;
  CHECK(has(answer(get("/ride"), r.link, rides, none), "No rides yet"));
  rides.begin("1733330000", RideStore::Fit, 5, "Rolling <hills>, 24.3 km");
  rides.append((const uint8_t*)"\x0e\x10" "FIT", 5);
  rides.finish();
  WebReply page = answer(get("/ride"), r.link, rides, none);
  CHECK_EQ(page.status, 200);
  CHECK(has(page, "Rolling &lt;hills&gt;, 24.3 km"));
  CHECK(has(page, "href=\"/ride/1733330000.fit\" download=\"ride-1733330000.fit\""));
  CHECK(has(page, "https://www.strava.com/upload/select"));
  CHECK(!has(page, ".jpg"));  // no picture sent
  WebReply fit = answer(get("/ride/1733330000.fit"), r.link, rides, none);
  CHECK_EQ(fit.status, 200);
  CHECK_EQ(fit.size, 5);
  CHECK(fit.data && memcmp(fit.data, "\x0e\x10" "FIT", 5) == 0);
  CHECK(fit.filename == "ride-1733330000.fit");
  CHECK_EQ(answer(get("/ride/1733330000.jpg"), r.link, rides, none).status, 404);
  CHECK_EQ(answer(get("/ride/99.fit"), r.link, rides, none).status, 404);
  CHECK_EQ(answer(get("/ride/../x.fit"), r.link, rides, none).status, 404);

  std::string id;
  RideStore::Kind k;
  CHECK(ride_file_path("/ride/42.jpg", &id, &k) && id == "42" && k == RideStore::Picture);
  CHECK(!ride_file_path("/ride/42.png", &id, &k));
  CHECK(!ride_file_path("/ride/.fit", &id, &k));
  CHECK_EQ(upload_reply(false, "no room").status, 400);
}

TEST(perf_reports) {
  Rig r(true);
  RideStore rides, perf;
  CHECK(has(answer(get("/perf"), r.link, rides, perf), "None yet"));
  WebReply missing = answer(get("/perf/latest.txt"), r.link, rides, perf);
  CHECK_EQ(missing.status, 404);
  CHECK(missing.type.find("text/plain") == 0);
  auto put = [&](const char* id, const std::string& text, const char* title) {
    return perf.begin(id, RideStore::Fit, text.size(), title) && perf.append((const uint8_t*)text.data(), text.size()) &&
           perf.finish();
  };
  CHECK(put("1764886800", "TRAILHEAD PERFORMANCE REPORT\nfirst", "Scenery tour"));
  CHECK(put("1764890000", "TRAILHEAD PERFORMANCE REPORT\nsecond", "Ride: <Rolling>"));
  WebReply page = answer(get("/perf"), r.link, rides, perf);
  CHECK_EQ(page.status, 200);
  CHECK(has(page, "href=\"/perf/latest.txt\""));
  CHECK(has(page, "href=\"/perf/1764886800.txt\">Scenery tour</a>"));
  CHECK(has(page, "Ride: &lt;Rolling&gt;"));
  CHECK(page.body.find("1764890000") < page.body.find("1764886800"));  // newest first
  WebReply latest = answer(get("/perf/latest.txt"), r.link, rides, perf);
  CHECK_EQ(latest.status, 200);
  CHECK(latest.type == "text/plain; charset=utf-8");
  CHECK(latest.filename.empty());  // shown, not saved
  CHECK(latest.data && std::string((const char*)latest.data, latest.size) == "TRAILHEAD PERFORMANCE REPORT\nsecond");
  WebReply first = answer(get("/perf/1764886800.txt"), r.link, rides, perf);
  CHECK(first.data && std::string((const char*)first.data, first.size) == "TRAILHEAD PERFORMANCE REPORT\nfirst");
  CHECK_EQ(answer(get("/perf/1.txt"), r.link, rides, perf).status, 404);
  CHECK_EQ(answer(get("/perf/../x.txt"), r.link, rides, perf).status, 404);
  CHECK_EQ(answer(get("/perf/1764886800.fit"), r.link, rides, perf).status, 404);
  CHECK_EQ(answer(get("/perf/.txt"), r.link, rides, perf).status, 404);
  // The home page counts them.
  CHECK(has(answer(get("/"), r.link, rides, perf), "Performance reports</a> (2)"));
}

int main() {
  RUN(home_and_not_found);
  RUN(store_keeps_the_newest_rides);
  RUN(ride_page_and_files);
  RUN(perf_reports);
  return report();
}

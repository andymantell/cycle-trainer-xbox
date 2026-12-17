// The performance report: sections, stalls, the text, and the request
// that takes it to the bridge.
#include <cstdio>
#include <string>

#include "http.h"
#include "perf_report.h"
#include "perf_share.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)
static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

static PerfSample sample(float ms, float gpu) {
  PerfSample s;
  s.frameMs = ms;
  s.cpuUpdateMs = 2, s.cpuRenderMs = ms - 2, s.waitMs = ms - 4;
  for (int i = 0; i < kPerfGpuTotal; i++) s.gpu[i] = gpu / kPerfGpuTotal;
  s.gpu[kPerfGpuTotal] = gpu;
  s.shadowDraws = 100, s.sceneDraws = 300, s.shadowTris = 200000, s.sceneTris = 1500000;
  s.appMemMB = 800, s.gpuMemMB = 1900;
  return s;
}

int main() {
  // Nothing recorded before start.
  {
    PerfRecorder r;
    r.add(sample(16.7f, 9), "");
    CHECK(r.frames() == 0);
  }
  // Two stops, a stall in the second, and the text.
  {
    PerfRecorder r;
    r.start("Scenery tour", 1764886800);
    PerfSetup su;
    su.version = "abc123";
    su.host = "Xbox (UWP)";
    su.adapter = "AMD Radeon";
    su.width = 1920, su.height = 1080, su.msaa = 2, su.quality = "Medium";
    su.appMemLimitMB = 5120, su.gpuBudgetMB = 4500;
    r.setSetup(su);
    r.section("Alpine: Log pile");
    for (int i = 0; i < 120; i++) r.add(sample(16.7f, 9), "Alpine, stage 1, 0.50 km");
    r.section("Canyon: Rock garden");
    for (int i = 0; i < 60; i++) r.add(sample(16.7f, 14), "Canyon, stage 1, 1.00 km");
    r.add(sample(33.3f, 20), "Canyon, stage 1, 1.10 km");  // a missed vblank: not a stall
    {
      PerfSample st = sample(120, 15);  // a stall
      st.drawMs = 1.5f;
      r.add(st, "Canyon, stage 1, 1.20 km");
    }
    for (int i = 0; i < 60; i++) r.add(sample(16.7f, 14), "Canyon, stage 1, 1.30 km");
    CHECK(r.frames() == 242);
    const std::string t = r.text(true);
    CHECK(has(t, "TRAILHEAD PERFORMANCE REPORT"));
    CHECK(has(t, "report: Scenery tour (finished)"));
    CHECK(has(t, "id: 1764886800"));
    CHECK(has(t, "build: abc123"));
    CHECK(has(t, "1920x1080, MSAA 2x, quality Medium"));
    CHECK(has(t, "memory: app 800 MB at most (limit 5120 MB), GPU 1900 MB at most (budget 4500 MB)"));
    CHECK(has(t, "in 2 sections"));
    CHECK(has(t, "stalls (frames over 2.5x the frames before them, 40 ms at least): 1"));
    CHECK(has(t, "frame 120.0 ms"));
    CHECK(has(t, "(render: drawing 1.5, the rest 0.5; outside update and render 0.0)"));
    CHECK(has(t, "Canyon: Rock garden  |  Canyon, stage 1, 1.20 km"));
    CHECK(!has(t, "frame 33.3 ms"));
    // The CSV: a header and a row a section, the slowest first in its list.
    CHECK(has(t, "section,frames,seconds,fps,frame_avg"));
    CHECK(has(t, "\"Alpine: Log pile\",120,"));
    CHECK(has(t, "\"Canyon: Rock garden\",122,"));
    CHECK(t.find("  Canyon: Rock garden: gpu") < t.find("  Alpine: Log pile: gpu"));
    CHECK(has(t, "Alpine: Log pile: gpu 9.0 ms"));
    // Frames shown for two refreshes or more.
    CHECK(has(t, ",1,1,-,-,-,-,0,0,0.00,0.00,0.00\n"));  // the canyon's: one at 2 vblanks, one at 3+ (no update parts)
    CHECK(has(t, "== SLOWEST UPDATES"));
  }
  // The update's parts, where the host gave them.
  {
    PerfRecorder r;
    r.start("Scenery tour", 1);
    for (int i = 0; i < 20; i++) {
      r.section("Alpine: Rock roll");
      PerfSample s;
      s.frameMs = 16.7f, s.cpuUpdateMs = 10;
      s.updStreamMs = 6, s.updAheadMs = 2, s.updParticlesMs = 0.5f, s.updWakeMs = 0.5f, s.updStreamVerts = 30000;
      s.building = i < 10;
      r.add(s, "");
    }
    const std::string t = r.text(true);
    CHECK(has(t, "Alpine: Rock roll: update 10.0 p95 10.0 (stream 6.00 for 30k verts, ahead 2.00, particles 0.50, wake 0.50, rest 1.00), next stage building 50% of frames; main-thread uploads 0.0 a frame"));
  }
  // A long section splits by the minute; the same label again doesn't start another.
  {
    PerfRecorder r;
    r.start("Ride: Rolling hills", 1);
    for (int i = 0; i < 150 * 60; i++) {
      r.section("Stage 1 (Alpine)", 60);
      r.add(sample(16.6667f, 9), "");
    }
    const std::string t = r.text(false);
    CHECK(has(t, "(ended part way)"));
    CHECK(has(t, "\"Stage 1 (Alpine)\","));
    CHECK(has(t, "\"Stage 1 (Alpine) @ 1:00\","));
    CHECK(has(t, "\"Stage 1 (Alpine) @ 2:00\","));
    CHECK(!has(t, "@ 3:00"));
    CHECK(has(t, "in 3 sections"));
  }
  // Labels with quotes stay one CSV field.
  {
    PerfRecorder r;
    r.start("x", 1);
    r.section("The \"big\" one");
    r.add(sample(16.7f, -1), "");
    CHECK(has(r.text(true), "\"The \"\"big\"\" one\",1,"));
  }
  // To the bridge: POST /perf with the id, size and title, the text as a file.
  {
    HttpRequest q = perfRequest("192.168.0.14", 1764886800, "Scenery tour", "hello report");
    CHECK(q.method == "POST");
    CHECK(q.url == "http://192.168.0.14/perf?id=1764886800&size=12&title=Scenery%20tour" ||
          q.url == "http://192.168.0.14/perf?id=1764886800&size=12&title=Scenery+tour");
    CHECK(has(q.body, "hello report"));
    CHECK(has(q.body, "filename=\"perf-1764886800.txt\""));
    CHECK(!q.headers.empty() && has(q.headers[0].second, "multipart/form-data"));
  }
  // Sent through the host's transport; the bridge's answer comes back.
  {
    std::string got;
    setHttp([&](const HttpRequest& q) {
      got = q.url;
      return HttpResponse{200, "ok", ""};
    });
    PerfShare sh;
    sh.send("10.0.0.2", 5, "Ride", "text");
    sh.settle();
    sh.poll();
    CHECK(sh.step() == PerfShare::Step::Sent);
    CHECK(sh.pageUrl() == "http://10.0.0.2/perf");
    CHECK(has(got, "http://10.0.0.2/perf?id=5"));
    setHttp([](const HttpRequest&) { return HttpResponse{400, "too big", ""}; });
    sh.send("10.0.0.2", 6, "Ride", "text");
    sh.settle();
    sh.poll();
    CHECK(sh.step() == PerfShare::Step::Failed);
    CHECK(sh.error() == "the handlebars said too big");
    setHttp(nullptr);
  }
  std::printf("%s\n", failures ? "FAILED" : "perf_report: ok");
  return failures ? 1 : 0;
}

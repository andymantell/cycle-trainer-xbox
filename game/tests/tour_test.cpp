// The scenery tour: every leg builds and has things to stop at, the tour
// rides from the first leg to the last, stop by stop, and times them.
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "meshes.h"
#include "stage_demo.h"
#include "tour.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      failures++;                                      \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

int main() {
  StageDemo demo;
  std::string err;
  CHECK(demo.buildTour(Quality::Medium, ShotView::Chase, &err), "buildTour: %s", err.c_str());
  if (failures) return 1;
  const size_t legs = tourLegs().size();
  // Every biome a ride can go to is on it.
  for (int b = 0; b < kRideBiomes; b++) {
    bool on = false;
    for (const TourLeg& l : tourLegs()) on |= int(l.biome) == b;
    CHECK(on, "biome %d not on the tour", b);
  }
  int lastStage = -1, stops = 0;
  for (int guard = 0; guard < 400 && !demo.tour().done; guard++) {
    const StageDemo::Tour& t = demo.tour();
    if (demo.stageIndex() != lastStage) {
      lastStage = demo.stageIndex();
      const Course& c = demo.stage().course;
      std::printf("leg %d %s: %zu stops:", lastStage + 1, demo.tourLegName().c_str(), t.stops.size());
      for (const TourStop& s : t.stops) std::printf(" [%.0f %s]", s.s, s.what.c_str());
      std::printf("\n");
      CHECK(t.stops.size() >= (c.isClimb() ? 2u : 3u), "leg %d has only %zu stops", lastStage + 1, t.stops.size());
      for (size_t i = 0; i < t.stops.size(); i++) {
        CHECK(t.stops[i].s > kTourLead && t.stops[i].s < c.length - 100, "stop %zu at %.0f of %.0f", i, t.stops[i].s, c.length);
        if (i) CHECK(t.stops[i].s > t.stops[i - 1].s, "stops out of order");
      }
    }
    // At the stop: a little way before it, riding on.
    const float want = t.stops[size_t(t.stop)].s - kTourLead;
    CHECK(std::fabs(demo.s() - want) < 1, "rider at %.0f, not %.0f", demo.s(), want);
    for (int f = 0; f < 8; f++) {
      demo.advance(0.25f);
      demo.tourFrame(16.7f, 12.0f);
    }
    CHECK(demo.s() > want + 5 || demo.tour().stop != t.stop, "not riding on from the stop");
    demo.tourStep(1);
    stops++;
  }
  CHECK(demo.tour().done, "tour didn't finish");
  CHECK(lastStage == int(legs) - 1, "ended on leg %d of %zu", lastStage + 1, legs);
  CHECK(int(demo.tour().timings.size()) == stops, "%zu timings for %d stops", demo.tour().timings.size(), stops);
  std::vector<std::string> text = tourText(demo.tour().timings, true);
  CHECK(text.size() == size_t(stops) + legs + 1, "report has %zu lines", text.size());
  for (size_t i = 0; i < text.size() && i < 4; i++) std::printf("%s\n", text[i].c_str());
  std::printf("%d stops on %zu legs, about %.0f min\n", stops, legs, tourMinutes());
  if (failures) return 1;
  std::printf("tour_test: ok\n");
  return 0;
}

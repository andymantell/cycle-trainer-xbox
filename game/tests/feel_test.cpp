// Feel the trail (feel.h): what each ground drags, and that a real stage's
// ground reaches both the rider's speed and what the trainer is sent.
// feel_test --print: each biome's trail, what share of it is what.
#include "feel.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "biome.h"
#include "control.h"
#include "scenery.h"
#include "stage.h"
#include "stage_demo.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)
#define NEAR(a, b) CHECK(std::fabs((a) - (b)) < 1e-4f)

static void grounds() {
  const float dirt = groundCrr(Surface::Dirt);
  NEAR(dirt, bikeCrr(Bike::Mtb));  // packed dirt rides as the trail always has
  for (int i = 0; i < kSurfaces; i++) {
    const float c = groundCrr(Surface(i));
    CHECK(c >= 0.005f && c <= 0.05f);
  }
  CHECK(groundCrr(Surface::Wood) < dirt && groundCrr(Surface::Gravel) > dirt);
  CHECK(groundCrr(Surface::Sand) > groundCrr(Surface::Gravel));
  CHECK(groundCrr(Surface::Dirt, 1) > groundCrr(Surface::Dirt, 0.5f));
  CHECK(groundCrr(Surface::Dirt, 0.4f, true) > groundCrr(Surface::Dirt, 0.4f));
  CHECK(groundCrr(Surface::Ford) >= groundCrr(Surface::Dirt, 1, true));
  NEAR(groundCrr(Surface::Wood, 1), groundCrr(Surface::Wood));  // boards go over the mud

  NEAR(feltCrr(kFeelOff, 0.05f), dirt);
  NEAR(feltCrr(kFeelFull, 0.05f), 0.05f);
  NEAR(feltCrr(kFeelGentle, 0.05f), (dirt + 0.05f) / 2);
  NEAR(dragGrade(kTrainerCrr), 0.0f);
  NEAR(dragGrade(0.025f), 2.0f);

  // It comes on within a few metres, however the frames fall.
  float a = easeCrr(dirt, 0.05f, 3), b = dirt;
  for (int i = 0; i < 30; i++) b = easeCrr(b, 0.05f, 0.1f);
  NEAR(a, b);
  CHECK(a > 0.045f);
  NEAR(easeCrr(dirt, 0.05f, 0), dirt);
}

// A light rider at 35 W keeps moving through the worst of it.
static void lowPower() {
  Course flat = makeCourse("flat", {{2000, 0, ""}}, 0, 1);
  RideParams p;
  p.mass = 50;
  p.crr = feltCrr(kFeelGentle, groundCrr(Surface::Ford));
  Ride r;
  for (int i = 0; i < 60 * 20; i++) r.step(flat, 35, 1.0f / 60, p);
  CHECK(r.v > 1.5f);
}

static void trainerFeelsIt() {
  Course flat = makeCourse("flat", {{2000, 0, ""}}, 0, 1);
  ControlInput in;
  in.course = &flat;
  in.s = 100;
  in.difficulty = 0.5f;
  in.drag = 2;
  NEAR(trainerAsk(in).grade, 2.0f);  // the difficulty is the hills', not the ground's
  in.paused = true;
  NEAR(trainerAsk(in).grade, 0.0f);
}

static WorkoutSpec trail(BiomeId b) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 4, spec.scenery = int(b) + 1, spec.bike = 1;
  return spec;
}

static void onAStage() {
  StageDemo w;
  std::string err;
  CHECK(w.build(trail(BiomeId::Rainforest), false, Quality::Low, ShotView::Chase, &err));
  CHECK(w.feel == kFeelOff);  // the menu's ride and the tour are as they were
  w.advance(0.1f);
  NEAR(w.params().crr, bikeCrr(Bike::Mtb));
  w.feel = kFeelFull;
  float lo = 1, hi = 0;
  const Stage& st = w.stage();
  for (float s = 20; s < st.course.length - 100; s += 25) {
    w.scrub(s - w.s());
    for (int i = 0; i < 20; i++) w.advance(0.05f);
    lo = std::min(lo, w.params().crr), hi = std::max(hi, w.params().crr);
  }
  CHECK(lo >= 0.008f && hi <= 0.0501f && hi > 0.025f && hi > lo * 1.3f);
}

static void print() {
  std::printf("%-12s %6s %6s %6s  share of the trail over 2%%, 3%%, 4%%; changes a km\n", "biome", "mean%", "min%", "max%");
  for (int b = 0; b < kRideBiomes; b++) {
    Journey j(trail(BiomeId(b)), false);
    auto st = buildStage(j.nextCourse(), 0, true, 1);
    float sum = 0, lo = 1, hi = 0, crr = 0.011f, sent = crr;
    int n = 0, over[3] = {}, jumps = 0;
    for (float s = 0; s < st->course.length; s++, n++) {
      crr = easeCrr(crr, groundCrr(st->sound.at(s).surface, st->terrain->mudAt(s), st->terrain->poolLevelAt(s) > -1e8f), 1);
      sum += crr, lo = std::min(lo, crr), hi = std::max(hi, crr);
      for (int k = 0; k < 3; k++) over[k] += crr > 0.02f + 0.01f * float(k);
      if (std::fabs(crr - sent) > 0.004f) sent = crr, jumps++;
    }
    std::printf("%-12s %6.2f %6.2f %6.2f  %3d%% %3d%% %3d%%  %.0f\n", biome(BiomeId(b)).key, 100 * sum / float(n), 100 * lo, 100 * hi,
                100 * over[0] / n, 100 * over[1] / n, 100 * over[2] / n, float(jumps) * 1000 / float(n));
  }
}

int main(int argc, char** argv) {
  preloadParts();
  if (argc > 1 && std::strcmp(argv[1], "--print") == 0) return print(), 0;
  grounds();
  lowPower();
  trainerFeelsIt();
  onAStage();
  if (failures) std::printf("%d failures\n", failures);
  else std::printf("feel: all passed\n");
  return failures ? 1 : 0;
}

// Today's trail: the date alone decides it, every place gets its turn, and
// the road is the same whoever rides.
#include <cmath>
#include <cstdio>
#include <set>

#include "../core/biome.h"
#include "../core/paths.h"
#include "../core/profile.h"
#include "../core/stage.h"
#include "../core/today.h"

static int failures = 0;
#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      std::printf("FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond); \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
      failures++;                                            \
    }                                                        \
  } while (0)

int main() {
  setDataRoot(TRAINER_ROOT);
  CHECK(cardMode(kTodayCard) == Mode::Rolling && kTodayCard < kRideCards, "a free-form ride");

  std::set<unsigned> seeds;
  std::set<int> places;
  int last = -1;
  const long from = 20800;  // (December 2026)
  for (long d = from; d < from + 400; d++) {
    const WorkoutSpec a = todaySpec(d, false), b = todaySpec(d, false), kids = todaySpec(d, true);
    CHECK(a.seed == b.seed && a.scenery == b.scenery && a.hillGrade == b.hillGrade, "day %ld is one ride", d);
    CHECK(kids.seed == a.seed && kids.scenery == a.scenery && kids.obstacles == 1 && a.obstacles == 2, "gentle changes the obstacles only");
    CHECK(a.scenery >= 1 && a.scenery <= kRideBiomes, "a place to ride: %d", a.scenery);
    CHECK(a.scenery != last, "day %ld is somewhere new", d);
    CHECK(a.minutes == kTodayMinutes && a.bike == 1 && a.seed > 1 && a.sameRoute, "15 minutes on the mountain bike");
    CHECK(a.hillGrade >= 4 && a.hillGrade <= 7.5f, "rideable hills: %.1f", a.hillGrade);
    seeds.insert(a.seed), places.insert(a.scenery), last = a.scenery;
  }
  CHECK(seeds.size() == 400, "a new road each day: %zu of 400", seeds.size());
  CHECK(int(places.size()) == kRideBiomes, "every place comes up: %zu", places.size());
  // Every place in a round of kRideBiomes days, none twice.
  for (long r = from / kRideBiomes; r < from / kRideBiomes + 20; r++) {
    std::set<int> round;
    for (int i = 0; i < kRideBiomes; i++) round.insert(todaySpec(r * kRideBiomes + i, false).scenery);
    CHECK(int(round.size()) == kRideBiomes, "round %ld has %zu places", r, round.size());
  }

  // Long enough: 15 minutes at an easy pace needs a road that goes on.
  Journey one(todaySpec(from, false), false), two(todaySpec(from, false), false);
  for (int i = 0; i < 3; i++) {
    const Course a = one.nextCourse(), b = two.nextCourse();
    CHECK(a.length == b.length && a.height == b.height && a.biome == b.biome, "stage %d is the same road twice", i + 1);
    CHECK(a.bike == Bike::Mtb && int(a.biome) == todaySpec(from, false).scenery - 1, "a trail in today's place");
  }

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("today tests passed\n");
  return failures ? 1 : 0;
}

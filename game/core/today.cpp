#include "today.h"

#include <utility>

#include "biome.h"

namespace {
// Scrambled the same way by every compiler (the standard library's
// distributions aren't).
unsigned scramble(unsigned x) {
  x = (x ^ (x >> 16)) * 0x45d9f3bu;
  x = (x ^ (x >> 16)) * 0x45d9f3bu;
  return x ^ (x >> 16);
}

// Every place once, in an order of round `r`'s own.
void shuffled(long r, int (&order)[kRideBiomes]) {
  for (int i = 0; i < kRideBiomes; i++) order[i] = i;
  unsigned h = scramble(unsigned(r) + 101u);
  for (int i = kRideBiomes - 1; i > 0; i--) {
    h = scramble(h + unsigned(i));
    std::swap(order[i], order[h % unsigned(i + 1)]);
  }
}

int placeOn(long day) {
  const long round = day >= 0 ? day / kRideBiomes : (day - kRideBiomes + 1) / kRideBiomes;
  const int at = int(day - round * kRideBiomes);
  int order[kRideBiomes], before[kRideBiomes];
  shuffled(round, order);
  shuffled(round - 1, before);
  // Never the same place two days running, over the join of two rounds
  // either (a swap in the middle, so the round's own last day is as shuffled).
  if (order[0] == before[kRideBiomes - 1]) std::swap(order[0], order[kRideBiomes / 2]);
  return order[at];
}
}  // namespace

WorkoutSpec todaySpec(long day, bool gentle) {
  WorkoutSpec s = defaultSpec(Mode::Rolling);
  const unsigned h = scramble(unsigned(day) + 7919u);
  s.title = "Today's trail";
  s.minutes = kTodayMinutes;
  s.warmMin = 2;
  s.hillGrade = 4.0f + 0.5f * float(h % 8);  // 4 to 7.5%
  s.scenery = placeOn(day) + 1;
  s.bike = 1;
  s.obstacles = gentle ? 1 : 2;
  s.seed = 2 + (h >> 3) % (1u << 30);
  s.sameRoute = true;  // (the day's own: the menu mustn't draw a new one)
  s.ftp = 200, s.mass = 83;
  return s;
}

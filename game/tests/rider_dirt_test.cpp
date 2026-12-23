// Mud building up on the rider and the bike (rider_dirt.h): it grows on
// wet muddy trail, faster on deeper mud; dry dusty trail gives a paler
// film that never cakes; it takes the ground's colour; firm clean ground
// slowly sheds it, rain and a ford wash it off. And where it lands
// (Rider::splash): the tyres' height and the seat of the shorts most, the
// helmet least.
#include <cmath>
#include <cstdio>

#include "rider.h"
#include "rider_dirt.h"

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

namespace {
// Ridden metres over g at 6 m/s, in 5 m steps.
RiderDirt after(RiderDirt d, const RiderDirt::Ground& g, float metres) {
  for (float m = 0; m < metres; m += 5) d.ride(g, 5, 5 / 6.0f);
  return d;
}
float luma(Vector4 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
}  // namespace

int main() {
  RiderDirt::Ground peat, red, dusty, firm, rain, ford, puddle;
  peat.mud = 0.9f, peat.tint = {0x3a, 0x2c, 0x22, 255}, peat.soaked = 1;  // the moor's peat
  red.mud = 0.9f, red.tint = {0x8a, 0x4a, 0x30, 255}, red.soaked = 1;     // red-brown earth
  dusty.dust = 1, dusty.tint = {0xb0, 0x98, 0x78, 255};                    // a dry trail
  rain.rain = 1, rain.soaked = 1;
  ford.splash = 1;
  puddle.splash = 1, puddle.puddle = true;

  // Clean to start; a little mud is a little, a long muddy stretch cakes him.
  RiderDirt clean;
  CHECK(clean.amount == 0 && clean.shade().w == 0, "starts clean");
  RiderDirt a = after(clean, peat, 100), b = after(clean, peat, 600);
  CHECK(a.amount > 0.15f && a.amount < b.amount, "mud builds: %.2f after 100 m, %.2f after 600 m", a.amount, b.amount);
  CHECK(b.amount > 0.8f && b.amount <= 1, "caked after 600 m: %.2f", b.amount);
  RiderDirt thin = clean;
  RiderDirt::Ground damp = peat;
  damp.mud = 0.2f;
  thin = after(thin, damp, 2000);
  CHECK(thin.amount < 0.6f && thin.amount > 0.2f, "thin mud only spatters: %.2f", thin.amount);
  CHECK(b.wet > 0.8f && b.lie().x > 0.5f, "fresh mud is wet: %.2f", b.wet);
  // It is the colour of the ground it came off.
  Vector4 pc = b.shade(), rc = after(clean, red, 600).shade();
  CHECK(rc.x > rc.z * 1.5f && rc.x > pc.x, "red earth gives red-brown mud");
  // Dust: paler, a film, never caked.
  RiderDirt d = after(clean, dusty, 3000);
  CHECK(d.amount > 0.3f && d.amount <= RiderDirt::kDustMost + 1e-4f, "dust as far as dust goes: %.2f", d.amount);
  CHECK(d.dust > 0.9f && d.wet < 0.05f && luma(d.shade()) > luma(pc) * 2, "dust is dry and pale");
  CHECK(d.lie().y > b.lie().y && d.lie().z < b.lie().z, "dust a soft film, mud spatter that hides");
  // Wet ground lays no dust.
  RiderDirt::Ground wetDust = dusty;
  wetDust.soaked = 1;
  CHECK(after(clean, wetDust, 1000).amount < 0.01f, "a soaked dusty trail gives no dust");
  // Firm clean ground: it dries on, then slowly flakes away.
  RiderDirt e = after(b, firm, 1200);
  CHECK(e.wet < 0.1f && e.amount < b.amount && e.amount > b.amount - 0.2f, "dries, sheds slowly: %.2f -> %.2f", b.amount, e.amount);
  CHECK(after(b, firm, 20000).amount < 0.05f, "gone after a long dry way");
  // Rain washes it off, and keeps it wet; a stream through a ford washes some at once; a muddy puddle adds to it.
  RiderDirt w = after(b, rain, 600);
  CHECK(w.amount < b.amount - 0.2f && w.wet > 0.5f, "rain washes: %.2f -> %.2f", b.amount, w.amount);
  RiderDirt::Ground peatRain = peat;
  peatRain.rain = 1;
  CHECK(after(clean, peatRain, 600).amount > 0.8f, "riding on through mud in the rain still cakes him");
  RiderDirt f = after(b, ford, 10);
  CHECK(f.amount < b.amount - 0.1f, "a ford washes: %.2f -> %.2f", b.amount, f.amount);
  CHECK(after(clean, puddle, 40).amount > 0.05f, "a muddy puddle adds mud");

  // Where it lands: the tyres' height and the seat most, the helmet least;
  // the down tube's underside more than its top.
  const float shoe = Rider::splash({-0.25f, 0.30f, 0.125f}, {0, 0, 1});
  const float seat = Rider::splash({-0.35f, 0.98f, 0}, {-0.7f, -0.7f, 0});
  const float chest = Rider::splash({0.05f, 1.35f, 0.15f}, {0.7f, 0.3f, 0.6f});
  const float helmet = Rider::splash({0.2f, 1.75f, 0}, {0, 1, 0});
  const float under = Rider::splash({0.15f, 0.55f, 0}, {0.3f, -0.95f, 0}), over = Rider::splash({0.15f, 0.62f, 0}, {-0.3f, 0.95f, 0});
  CHECK(shoe > 0.8f && seat > 0.6f && helmet < 0.2f && chest < seat && under > over,
        "splash: shoe %.2f seat %.2f chest %.2f helmet %.2f, down tube under %.2f over %.2f", shoe, seat, chest, helmet, under, over);

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("rider dirt: ok\n");
  return failures ? 1 : 0;
}

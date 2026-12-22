// The rider leans into a bend, never out of it: on a right-hand bend the
// bike's top tips to the rider's right, on a left-hand one to the left, by
// about the angle that balances the turn. No window needed.
#include <cmath>
#include <cstdio>

#include "rider.h"
#include "profile.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)

// A flat road bending at a constant radius: dir +1 to the right, -1 left, 0 straight.
static Road bend(float radius, int dir) {
  Road r;
  r.lead = 50;
  float heading = 0;  // radians from +X; to the right is towards +Z
  Vector3 p{0, 0, 0};
  for (int i = 0; i < 200; i++) {
    Vector3 f{std::cos(heading), 0, std::sin(heading)};
    RoadPoint rp{};
    rp.pos = p;
    rp.forward = f;
    rp.right = Vector3Normalize(Vector3CrossProduct(f, {0, 1, 0}));
    r.pts.push_back(rp);
    p = Vector3Add(p, f);
    heading += dir / radius;
  }
  return r;
}

// The bike's lean, radians: positive when its top tips to the road's right.
static float leanOf(const Rider& rider, const Road& road, float v) {
  Ride ride;
  ride.s = 50;
  ride.v = v;
  Matrix m = rider.pose(road, Course{}, ride);
  Vector3 up{m.m4, m.m5, m.m6};
  Vector3 right = road.at(ride.s).right;
  return std::asin(Vector3DotProduct(up, right));
}

int main() {
  // The same pose serves road, mountain bike, ghost and title-screen riders.
  Rider rider;
  rider.laneOffset = 0;
  // Right-hand bend: lean right. Left-hand bend: lean left.
  CHECK(leanOf(rider, bend(20, +1), 6) > 0.05f);
  CHECK(leanOf(rider, bend(20, -1), 6) < -0.05f);
  // Straight: upright.
  CHECK(std::fabs(leanOf(rider, bend(20, 0), 10)) < 1e-3f);
  // Standing still: upright, even in a bend.
  CHECK(std::fabs(leanOf(rider, bend(20, +1), 0)) < 1e-3f);

  // About the balancing angle, atan(v^2 / (g r)): 6 m/s round 20 m is ~10 degrees.
  float want = std::atan(6.0f * 6.0f / (9.81f * 20.0f));
  float got = leanOf(rider, bend(20, +1), 6);
  CHECK(std::fabs(got - want) < 0.03f);
  // Faster leans further; a tight singletrack switchback never past ~30 degrees.
  CHECK(leanOf(rider, bend(20, +1), 9) > got);
  float hairpin = leanOf(rider, bend(7, -1), 12);
  CHECK(hairpin < -0.4f && hairpin >= -0.52f);

  // The mountain bike's suspension: over a short sharp bump the wheels go
  // up into the bike and the bike itself hardly rises; on a long steady
  // rise it rides up with the ground; settled, it sits at sag.
  {
    Rider mtb;
    mtb.load(kJerseys[0], Bike::Mtb);
    Road flat = bend(20, 0);
    Road bump = flat;
    bump.pts[110].pos.y += 0.08f;  // a root or a stone, 8 cm
    Ride ride;
    ride.v = 7;
    float most[2] = {0, 0}, rise = 0;
    for (ride.s = 50; ride.s < 70; ride.s += 7.0f / 60) {
      Matrix m = mtb.pose(bump, Course{}, ride);
      for (int i = 0; i < 2; i++) most[i] = std::max(most[i], mtb.travel(i));
      rise = std::max(rise, m.m13);
    }
    CHECK(most[0] > 0.03f && most[1] > 0.03f);  // both wheels soaked it up
    CHECK(rise < 0.03f + 0.04f);                  // the bike rose under half of it
    CHECK(std::fabs(mtb.travel(0)) < 0.005f && std::fabs(mtb.travel(1)) < 0.005f);
    // Settled on flat ground: the model's own pose (0.03 up, as the road bike).
    Matrix m = mtb.pose(flat, Course{}, ride);
    CHECK(std::fabs(m.m13 - 0.03f) < 0.005f);

    // Off a 40 cm drop the bike flies: it leaves the lip level, falls as
    // things fall (0.29 s, 2 m on at this speed), lands on its springs and
    // is back at rest a few metres on.
    {
      Road drop = flat;
      Road::Over o;
      o.from = 80;
      for (int i = 0; i <= 200; i++) o.y.push_back(std::min(float(i) * 0.1f / 15, 1.0f) * 0.4f);
      o.y.back() = 0;  // the lip, at 100 m
      drop.over = {o};
      Rider r;
      r.load(kJerseys[0], Bike::Mtb);
      float air = 0, airTo = 0, low = 1;
      Matrix e{};
      for (ride.s = 50; ride.s < 115; ride.s += 7.0f / 60) {
        e = r.pose(drop, Course{}, ride);
        const float over = e.m13 - 0.03f - drop.at(ride.s).pos.y;
        if (ride.s > 100) {
          air = std::max(air, over);
          if (over > 0.05f) airTo = ride.s;
          low = std::min(low, over);
        }
      }
      CHECK(air > 0.25f && air < 0.5f);
      CHECK(airTo > 101 && airTo < 103.5f);
      CHECK(low > -0.13f);
      CHECK(std::fabs(e.m13 - 0.03f) < 0.01f);
      r.unload();
    }

    // The linkage holds together: at sag it is as modelled; pushed up, the
    // axle rises by as much, the stays keep their length, the rocker turns
    // and the shock gets shorter, and shorter still the further it goes.
    Rider::Linkage rest = Rider::linkage(0);
    CHECK(std::fabs(rest.swing) < 1e-4f && std::fabs(rest.rocker) < 1e-4f && std::fabs(rest.stays) < 1e-4f);
    float last = rest.shock;
    float stays = Vector3Distance(rest.top, rest.rear);
    for (float d : {0.03f, 0.06f, 0.09f, 0.11f}) {
      Rider::Linkage k = Rider::linkage(d);
      CHECK(std::fabs(k.rear.y - rest.rear.y - d) < 1e-3f);
      CHECK(std::fabs(Vector3Distance(k.top, k.rear) - stays) < 1e-3f);
      CHECK(k.shock < last - 0.003f);
      last = k.shock;
    }
    CHECK(rest.shock - last > 0.02f && rest.shock - last < 0.06f);  // a shock's stroke, for 110 mm at the axle
    mtb.unload();
  }

  // His head looks into the bend ahead (both bikes): turned to the right
  // on a right-hand bend, the left on a left; about straight ahead on a
  // straight; never further round than a neck goes, even on a hairpin.
  // And it tips against the bike's lean, so his eyes stay nearer level.
  for (Bike b : {Bike::Road, Bike::Mtb}) {
    Rider r;
    r.laneOffset = r.trailOffset = 0;
    r.load(kJerseys[0], b);
    auto lookOn = [&](const Road& road, float v) {
      Ride ride;
      ride.v = v;
      for (ride.s = 40; ride.s < 60; ride.s += v / 60) r.pose(road, Course{}, ride);
      return r.look();
    };
    Rider::Look right = lookOn(bend(20, +1), 6), left = lookOn(bend(20, -1), 6), straight = lookOn(bend(20, 0), 8);
    CHECK(right.yaw > 0.2f && right.yaw <= Rider::kLookYaw);
    CHECK(left.yaw < -0.2f && left.yaw >= -Rider::kLookYaw);
    CHECK(std::fabs(straight.yaw) < 0.05f && std::fabs(straight.pitch) < 0.02f && std::fabs(straight.roll) < 1e-3f);
    CHECK(right.roll < -0.02f && left.roll > 0.02f);  // the bike leans right: his head less so
    Rider::Look hairpin = lookOn(bend(5, +1), 5);
    CHECK(hairpin.yaw > 0.5f && hairpin.yaw <= Rider::kLookYaw + 1e-5f);
    // The head is drawn, as its own part, for both bikes.
    int parts = 0;
    Ride ride;
    r.draw([&](const Mesh&, Matrix) { parts++; }, MatrixIdentity(), ride);
    CHECK(parts >= (b == Bike::Mtb ? 19 : 13));
    r.unload();
  }
  // The easing: the first look goes straight there, kept to the neck's
  // limits; then a metre on goes some of the way to a new one, not all;
  // a few bike lengths on it is there; going back holds still.
  {
    Rider::Looking k;
    Rider::follow(k, 10, 2.0f, -1.0f, 0);
    CHECK(std::fabs(k.yaw - Rider::kLookYaw) < 1e-6f && std::fabs(k.pitch + Rider::kLookDown) < 1e-6f);
    Rider::follow(k, 10, -2.0f, 1.0f, -1.0f);  // (no distance ridden: no change)
    CHECK(std::fabs(k.yaw - Rider::kLookYaw) < 1e-6f && std::fabs(k.roll) < 1e-6f);
    Rider::follow(k, 11, 0, 0, 0.3f);
    CHECK(k.yaw > 0.1f && k.yaw < 0.6f * Rider::kLookYaw && k.roll < 0 && k.roll > -0.45f * 0.3f);
    for (float s = 11.5f; s < 20; s += 0.5f) Rider::follow(k, s, 0, 0, 0.3f);
    CHECK(std::fabs(k.yaw) < 0.01f && std::fabs(k.roll + 0.45f * 0.3f) < 0.01f);
    Rider::follow(k, 19, 0.5f, 0, 0);
    CHECK(std::fabs(k.yaw) < 0.01f);
    Rider::follow(k, 500, -0.3f, 0.1f, 2.0f);  // (a jump along the route: straight there; the roll kept to its most)
    CHECK(std::fabs(k.yaw + 0.3f) < 1e-6f && std::fabs(k.pitch - 0.1f) < 1e-6f && std::fabs(k.roll + Rider::kLookRoll) < 1e-6f);
  }

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("rider lean: ok\n");
  return failures ? 1 : 0;
}

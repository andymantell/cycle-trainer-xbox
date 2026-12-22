// The trail dog and cat: in front of the rider at every pace, by how far the
// rider's best is up the trail; stopped, sitting to wait; let past when
// outrun, and in front again after; and always on the ground.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "companion.h"
#include "paths.h"
#include "meshes.h"
#include "stage_demo.h"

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
  setDataRoot(TRAINER_ROOT);
  CHECK(Companion::leadFor(-50, 3) == Companion::kClose, "well up on their best: close");
  CHECK(Companion::leadFor(200, 3) == Companion::kFar, "well down: far off, but in sight");
  CHECK(Companion::leadFor(12, 3) > Companion::leadFor(2, 3), "further off the further behind");

  StageDemo demo;
  std::string err;
  DemoOptions o;
  o.mtb = true, o.mode = "rolling", o.biome = "autumn", o.companion = CompanionKind::Dog;
  if (!demo.build(o, &err)) {
    std::printf("FAIL build: %s\n", err.c_str());
    return 1;
  }
  // (The build loads the models.)
  for (const char* a : {"mam_collie_", "mam_trailcat_"}) {
    for (const char* p : {"stand", "look", "sit", "w11", "t9", "r11"}) CHECK(hasPart(std::string(a) + p), "%s%s is there", a, p);
  }
  const Stage& st = demo.stage();
  using G = Companion::Gait;
  for (CompanionKind k : {CompanionKind::Dog, CompanionKind::Cat}) {
    Companion c;
    c.choose(k);
    float s = 30;
    c.place(st, s);
    float worst = 0, jump = 0;
    auto ride = [&](float v, float ahead, float secs) {
      for (float t = 0; t < secs; t += 1 / 60.0f) {
        const Vector3 was = c.pos();
        s += v / 60;
        c.update(st, s, v, ahead, 1 / 60.0f);
        const RoadPoint rp = st.road.at(s + c.lead());
        worst = std::max(worst, std::fabs(c.pos().y - rp.pos.y));
        jump = std::max(jump, std::fabs(c.pos().x - was.x) + std::fabs(c.pos().z - was.z));
      }
    };
    ride(1.0f, Companion::kNoPace, 20);  // 30 W up a hill
    CHECK(c.lead() > 4 && c.lead() < 12 && c.gait() == G::Walk, "at 1 m/s it walks, %.1f m in front (%d)", c.lead(), int(c.gait()));
    ride(k == CompanionKind::Dog ? 3.0f : 2.0f, Companion::kNoPace, 15);
    CHECK(c.lead() > 4 && c.lead() < 12 && c.gait() == G::Trot, "then trots, %.1f m (%d)", c.lead(), int(c.gait()));
    ride(7, Companion::kNoPace, 15);
    CHECK(c.lead() > 4 && c.lead() < 12 && c.gait() == G::Run, "then gallops, %.1f m (%d)", c.lead(), int(c.gait()));
    ride(5, 40, 12);
    CHECK(c.lead() > 18 && c.lead() < 27, "down on their best: far up the trail, %.1f m", c.lead());
    ride(5, -10, 14);
    CHECK(c.lead() > 3 && c.lead() < 7.5f, "up on it: close, %.1f m", c.lead());
    // From the chase camera (camera.cpp: 6.5 m back, 2.95 m up) its back
    // shows past the rider: over their helmet, or beside their shoulders.
    c.further = Companion::kChaseFurther;
    ride(5, -10, 8);
    int seen = 0, looks = 0;
    for (float t = 0; t < 40; t += 0.5f, looks++) {
      ride(5, t < 20 ? -10.0f : Companion::kNoPace, 0.5f);
      const float k = 6.5f / (6.5f + c.lead());  // the sight line, where it passes the rider
      const float up = 2.95f + (0.45f - 2.95f) * k, aside = std::fabs(c.side()) * k;
      seen += up > 1.8f || aside > 0.45f;
    }
    CHECK(seen > looks * 0.9f, "seen past the rider from the chase camera, %d of %d", seen, looks);
    c.further = 0;
    ride(5, -10, 14);
    ride(0, Companion::kNoPace, 20);
    CHECK(c.speed() == 0 && c.gait() == G::Sit && c.lead() > 3, "stopped: it sits and waits, %.1f m (%d)", c.lead(), int(c.gait()));
    // Outrun: aside as the rider comes by, then back in front.
    float aside = 9;
    for (float t = 0; t < 12; t += 1 / 60.0f) {
      s += 15.0f / 60;
      c.update(st, s, 15, Companion::kNoPace, 1 / 60.0f);
      if (std::fabs(c.lead()) < 0.8f) aside = std::min(aside, std::fabs(c.side()));
    }
    CHECK(aside > 0.7f && c.lead() < 0, "outrun at 15 m/s: let by on the edge (%.2f m aside, %.1f m)", aside, c.lead());
    ride(5, Companion::kNoPace, 20);
    CHECK(c.lead() > 4 && c.lead() < 12, "and in front again: %.1f m", c.lead());
    CHECK(worst < 0.6f && jump < 0.5f, "on the trail (%.2f m off its height at most, %.2f m a frame)", worst, jump);
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

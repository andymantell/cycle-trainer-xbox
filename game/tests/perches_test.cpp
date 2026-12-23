// Where the trail cat can get up beside the trail (perches.h): really flat
// tops, at a height a cat jumps, clear of the way, on every sort of trail.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "paths.h"
#include "perches.h"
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

int main(int argc, char** argv) {
  setDataRoot(TRAINER_ROOT);
  // A jump: from one end to the other, over the higher.
  const Vector3 a{0, 0, 0}, b{1, 0.8f, 0};
  const float all = leapTime(a, b);
  const Vector3 end = leapAt(a, b, all), late = leapAt(a, b, all * 0.8f);
  CHECK(all > 0.4f && all < 0.8f, "%.2f s up on to a boulder", all);
  CHECK(std::fabs(end.y - 0.8f) < 0.01f && std::fabs(end.x - 1) < 0.01f && late.y > 0.8f, "lands on it from above");

  std::vector<std::string> biomes{"autumn", "moor", "alpine"};
  if (argc > 1) biomes.assign(argv + 1, argv + argc);
  for (const std::string& name : biomes) {
    StageDemo demo;
    std::string err;
    DemoOptions o;
    o.mtb = true, o.mode = "rolling", o.biome = name;
    if (!demo.build(o, &err)) {
      std::printf("FAIL %s: %s\n", name.c_str(), err.c_str());
      return 1;
    }
    const Stage& st = demo.stage();
    const std::vector<Perch>& ps = st.scenery.perches;
    std::printf("%s: %d perches in %.0f m\n", name.c_str(), int(ps.size()), st.course.length);
    CHECK(ps.size() > 3, "%s: something to climb", name.c_str());
    float was = 0;
    for (const Perch& p : ps) {
      if (argc > 1) std::printf("  %6.0f m %5.1f m off, %.2f m up; up from %.1f %.1f, down to %.1f %.1f\n", p.at.s, p.at.off, p.height, p.up.s - p.at.s, p.up.off, p.down.s - p.at.s, p.down.off);
      CHECK(p.at.s >= was, "in order");
      was = p.at.s;
      const RoadPoint rp = st.road.at(p.at.s);
      const float x = rp.pos.x + rp.right.x * p.at.off, z = rp.pos.z + rp.right.z * p.at.off;
      CHECK(std::hypot(x - p.p.x, z - p.p.z) < 0.2f, "%.0f m: where it says it is", p.at.s);
      CHECK(std::fabs(p.at.off) > 1.2f && std::fabs(p.at.off) < 4.4f, "%.0f m: beside the way, %.1f m off", p.at.s, p.at.off);
      CHECK(p.height > 0.25f && p.height < 1.6f, "%.0f m: %.2f m up", p.at.s, p.height);
      CHECK(std::fabs(p.up.off) < std::fabs(p.at.off) + 0.3f && p.up.off * p.at.off > -0.5f, "%.0f m: up from the trail's side", p.at.s);
    }
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

// The trail dog and cat: in front of the rider at every pace, by how far the
// rider's best is up the trail; stopped, sitting to wait; let past when
// outrun, and in front again after; and always on the ground.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "companion.h"
#include "paths.h"
#include "meshes.h"
#include "raymath.h"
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

// How it moves its body, watched frame by frame: every point of the pose it's
// drawn in, against where it was the frame before (both in its own space).
struct Watcher {
  std::vector<std::vector<Vector3>> poses;
  std::vector<Vector3> was;
  float worst = 0, calm = 0, turnedStill = 0;  // m, over all its points (RMS), at most and when it isn't running or jumping; radians turned with no step taken
  int most = 0;
  std::string when;
  explicit Watcher(CompanionKind k) {
    const std::string base = k == CompanionKind::Dog ? "mam_collie_" : "mam_trailcat_";
    // (In the order companion.cpp puts them in.)
    auto one = [&](const std::string& n) {
      const Soup s = poseSoup(base + n);
      std::vector<Vector3> p;
      for (size_t i = 0; i < s.pos.size(); i += 37) p.push_back(s.pos[i]);
      poses.push_back(p);
    };
    auto run = [&](const std::string& n) {
      for (int i = 0; hasPart(base + n + std::to_string(i)); i++) one(n + std::to_string(i));
    };
    for (const char* g : {"w", "wt", "t", "tr", "r", "left", "right"}) run(g);
    one("stand"), run("down"), one("sit"), one("stand"), run("glance"), one("look"), one("stand"), run("leap");
    if (k == CompanionKind::Cat) one("stand");
    for (const char* n : {"sitl1", "sitl2", "sitr1", "sitr2", "sittail"}) one(n);
  }
  void see(const Companion& c, float facedBefore) {
    CHECK(int(poses.size()) == c.poses().count, "%zu poses, not %d", poses.size(), c.poses().count);
    int wanted = 0;
    const PoseMix m = c.body().mix(c.poses(), &wanted);
    most = std::max(most, wanted);
    std::vector<Vector3> now(poses[0].size());
    for (int i = 0; i < 4; i++)
      for (size_t k = 0; k < now.size(); k++) now[k] = Vector3Add(now[k], Vector3Scale(poses[size_t(m.pose[i])][k], m.w[i]));
    if (!was.empty()) {
      double sum = 0;
      for (size_t k = 0; k < now.size(); k++) sum += double(Vector3LengthSqr(Vector3Subtract(now[k], was[k])));
      const float moved = float(std::sqrt(sum / double(now.size())));
      if (c.gait() != Companion::Gait::Run) calm = std::max(calm, moved);
      if (moved > worst) worst = moved, when = "errand " + std::to_string(int(c.errand())) + ", gait " + std::to_string(int(c.gait())) + ", " + std::to_string(c.speed()) + " m/s";
    }
    was = now;
    const float turned = std::fabs(std::remainder(std::atan2(c.facing().z, c.facing().x) - facedBefore, 6.2832f));
    const CompanionBody& b = c.body();
    if (!b.going() && !b.turning() && !b.leaping()) turnedStill = std::max(turnedStill, turned);
  }
};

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
    c.errands = false;  // (those are below)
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
    for (float t = 0; t < 14; t += 1 / 60.0f) {
      const float v = std::min(15.0f, t * 4);  // (from a stop, down a steep hill)
      s += v / 60;
      c.update(st, s, v, Companion::kNoPace, 1 / 60.0f);
      if (std::fabs(c.lead()) < 0.8f) aside = std::min(aside, std::fabs(c.side()));
    }
    CHECK(aside > 0.7f && c.lead() < 0, "outrun at 15 m/s: let by on the edge (%.2f m aside, %.1f m)", aside, c.lead());
    ride(5, Companion::kNoPace, 20);
    CHECK(c.lead() > 4 && c.lead() < 12, "and in front again: %.1f m", c.lead());
    CHECK(worst < 0.6f && jump < 0.5f, "on the trail (%.2f m off its height at most, %.2f m a frame)", worst, jump);
  }

  // Off on its own: ahead, up on something (the cat), facing the rider as
  // they come, and with them again after. At a child's pace and a quick one.
  using E = Companion::Errand;
  for (CompanionKind k : {CompanionKind::Dog, CompanionKind::Cat})
    for (float v : {1.2f, 3.0f, 6.5f}) {
      Companion c;
      c.choose(k);
      float s = 30, worstStep = 0, worstRise = 0, sunk = 0, facing = -1, watched = 0, back = 0, away = 0, worstTurn = 0, sunkAt = 0, lost = 0;
      int went = 0, climbed = 0, seen = 0;
      c.place(st, s);
      E was = E::None;
      Watcher watch(k);
      while (s < st.course.length - 60) {
        const Vector3 p = c.pos(), f = c.facing();
        s += v / 60;
        c.update(st, s, v, Companion::kNoPace, 1 / 60.0f);
        const Vector3 q = c.pos();
        watch.see(c, std::atan2(f.z, f.x));
        worstStep = std::max(worstStep, std::hypot(q.x - p.x, q.z - p.z) * 60);
        worstRise = std::max(worstRise, std::fabs(q.y - p.y));
        worstTurn = std::max(worstTurn, std::fabs(std::remainder(std::atan2(c.facing().z, c.facing().x) - std::atan2(f.z, f.x), 6.2832f)));
        const E e = c.errand();
        if (const float d = st.terrain->surfaceAt(q.x, q.z) - q.y; e != E::Watch && d > sunk) sunk = d, sunkAt = s + c.lead();
        if (e == E::Dash && was == E::None) went++, watched = 0, seen = 0;
        if (e == E::Watch) {
          watched += 1 / 60.0f;
          climbed += was != E::Watch && c.onPerch();
          const Vector3 r = st.road.at(s).pos;
          const float d = std::max(0.01f, std::hypot(r.x - q.x, r.z - q.z));
          if (c.gait() == G::Sit && d > 2 && c.lead() > 1) facing = ((r.x - q.x) * c.watching().x + (r.z - q.z) * c.watching().z) / d, seen++;
          if (c.gait() == G::Sit && d > 2 && c.lead() > 1) lost = facing > 0.8f ? 0 : lost + 1 / 60.0f;
          // (Round a bend they get too far round for its head: it gets up and turns.)
          CHECK(lost < 0.6f, "%s at %.1f m/s, %.0f m: sat facing the rider (%.2f)", companionName(k), v, s, facing);
        }
        if (e != E::Watch && was == E::Watch) {
          CHECK(seen > 30 && watched > 1.5f && watched < 40, "%s at %.1f m/s, %.0f m: watched them come, %.1f s", companionName(k), v, s, watched);
          back = 0;
        }
        if (e == E::None) {
          away = c.lead() < 3 ? away + 1 / 60.0f : 0;
          back = std::max(back, away);
        }
        was = e;
      }
      std::printf("%s at %.1f m/s: off %d times, up on something %d; caught up in %.1f s at most; fastest %.1f m/s, %.2f m a frame up or down, %.2f rad a frame\n", companionName(k), v, went, climbed, back,
                  worstStep, worstRise, worstTurn);
      std::printf("  its body moves %.3f m a frame at most (%s), %.3f m but for running, %d poses at once, turns %.4f rad without a step\n", watch.worst, watch.when.c_str(), watch.calm, watch.most, watch.turnedStill);
      CHECK(watch.worst < 0.065f && watch.calm < 0.036f && watch.most <= 4, "never from one pose straight to another: %.3f m a frame (%s), %.3f m but for running, %d at once", watch.worst, watch.when.c_str(), watch.calm, watch.most);
      CHECK(watch.turnedStill < 0.02f, "it steps round, it doesn't spin: %.3f rad", watch.turnedStill);
      CHECK(went >= int(st.course.length / v / 130) && went <= int(st.course.length / v / 35) + 1, "now and then: %d times", went);
      CHECK(k == CompanionKind::Dog ? climbed == 0 : climbed * 2 >= went, "the cat climbs, the dog doesn't: %d of %d", climbed, went);
      CHECK(worstStep < 16 && worstRise < 0.2f && worstTurn < 0.35f, "no leaps but its own (%.1f m/s, %.2f m, %.2f rad)", worstStep, worstRise, worstTurn);
      CHECK(sunk < 0.25f, "never in the ground: %.2f m at %.0f m", sunk, sunkAt);
      CHECK(back < 15, "with them again in %.1f s", back);
    }
  {
    // Not while they're chasing their best, and sat there as long as they stop.
    Companion c;
    c.choose(CompanionKind::Cat);
    float s = 30;
    c.place(st, s);
    for (int i = 0; i < 60 * 150; i++) s += 3 / 60.0f, c.update(st, s, 3, 9, 1 / 60.0f);
    CHECK(c.errand() == E::None, "chasing their best: it keeps to its pace");
    s = 30, c.place(st, s);
    for (int i = 0; i < 60 * 300 && c.errand() != E::Watch; i++) s += 3 / 60.0f, c.update(st, s, 3, 0, 1 / 60.0f);
    CHECK(c.errand() == E::Watch, "with them at their best: off it goes");
    for (int i = 0; i < 60 * 40; i++) c.update(st, s, 0, 0, 1 / 60.0f);
    CHECK(c.errand() == E::Watch && c.gait() == G::Sit, "they stop: it sits and watches");
    // Scrubbed far along the trail, it isn't left behind.
    s += 400;
    for (int i = 0; i < 60 * 25; i++) s += 3 / 60.0f, c.update(st, s, 3, 0, 1 / 60.0f);
    CHECK(c.lead() > -15, "scrubbed on: it's there again (%.0f m)", c.lead());
  }
  {
    // A film of it (--look climb): all of it in a clip of 16 s, from its first frame.
    DemoOptions f = o;
    f.companion = CompanionKind::Cat, f.s = 300, f.look = "climb";
    demo.place(f);
    const Perch* perch = nullptr;
    for (const Perch& p : st.scenery.perches)
      if (!perch && p.at.s > 300) perch = &p;
    std::string parts;
    E was = E::None;
    float watched = 0;
    for (int i = 0; i < 480; i++) {
      demo.advance(1 / 30.0f);
      const E e = demo.companion().errand();
      watched += demo.companion().onPerch() ? 1 / 30.0f : 0;
      if (e != was) parts += std::to_string(i / 30) + "s:" + "ndUwD"[int(e)] + " ", was = e;
    }
    std::printf("film at %.0f m: %s, watched %.1f s, then %.1f m in front, rider at %.1f m/s\n", perch ? perch->at.s : -1, parts.c_str(), watched,
                demo.companion().lead(), demo.ride().v);
    CHECK(watched > 1.5f && watched < 9 && demo.companion().lead() > 3, "the clip shows all of it");
  }
  if (failures) std::printf("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}

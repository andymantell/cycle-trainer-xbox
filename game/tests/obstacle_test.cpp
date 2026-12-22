// Things to ride over on a mountain bike trail (obstacle.h): where they
// go, the effort each asks for, the line the rider is lifted along, and
// that each one's model is the shape the game rides. No window or GPU.
#include <cmath>
#include <set>
#include <cstdio>
#include <string>
#include <vector>

#include "biome.h"
#include "control.h"
#include "course.h"
#include "landform.h"
#include "meshes.h"
#include "obstacle.h"
#include "ride.h"
#include "road.h"
#include "workout.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)

// A stage of a ride as the game makes it (Journey::nextCourse).
static Course stageOf(Mode mode, BiomeId biome, unsigned seed, Bike bike, int level) {
  WorkoutSpec spec = defaultSpec(mode);
  spec.seed = seed;
  spec.bike = int(bike);
  WorkoutStream stream(spec);
  std::vector<Segment> segs = stream.nextStage(3000);
  if (bike == Bike::Mtb) segs = trailify(segs, seed);
  Course c = makeCourse("t", segs, 0, seed);
  c.biome = biome;
  c.bike = bike;
  c.roadWidth = bikeWidth(bike);
  c.obstacleLevel = level;
  return c;
}

int main() {
  // Each kind: a riding line that starts and ends on the trail and rises
  // between, in whole metres; a name; a push worth feeling but not a wall.
  for (int k = 0; k < kObstacleKinds; k++) {
    ObstacleKind kind = ObstacleKind(k);
    float len = obstacleLength(kind);
    // (Those shaped by featureProfile are checked over all their variants below.)
    const bool feature = kind > ObstacleKind::Rollers;
    CHECK(len >= 4 && len <= (feature ? 45 : 14) && len * 4 == std::floor(len * 4));
    CHECK(obstacleLift(kind, 0) == 0 && obstacleLift(kind, len) == 0);
    CHECK(obstacleLift(kind, -1) == 0 && obstacleLift(kind, len + 1) == 0);
    float top = 0;
    for (float x = 0; x <= len; x += 0.25f) {
      CHECK(obstacleLift(kind, x) >= 0);
      top = std::max(top, obstacleLift(kind, x));
      // Nothing a wheel couldn't roll up: under 1 in 3.
      if (!feature) CHECK(std::fabs(obstacleLift(kind, x + 0.25f) - obstacleLift(kind, x)) <= 0.25f * 0.34f);
    }
    CHECK(std::fabs(top - obstacleHeight(kind)) < 1e-4f && top < 1.0f);
    // (A rock garden's line is its stones' own tops: Scenery::rideOver.)
    CHECK(kind == ObstacleKind::RockGarden ? top == 0 : top > 0.05f);
    // (A drop and a jump ask for nothing: they're for the fun of it.)
    if (kind == ObstacleKind::Drop || kind == ObstacleKind::Tabletop || kind == ObstacleKind::Slab) CHECK(obstacleBump(kind) == 0);
    else CHECK(obstacleBump(kind) >= 2 && obstacleBump(kind) <= 6);
    CHECK(std::string(obstacleName(kind)).size() > 3);
  }

  // The models are the shape the rider is lifted along: from x = 0 to the
  // obstacle's length, across the whole trail, as tall as the line's top,
  // and under the wheels at every metre along the middle.
  for (int k = 0; k < kObstacleKinds; k++) {
    ObstacleKind kind = ObstacleKind(k);
    std::string name = obstacleModel(kind);
    if (name.empty()) {
      CHECK(kind >= ObstacleKind::Rollers || kind == ObstacleKind::Ladder);
      continue;
    }
    for (std::string n : kind == ObstacleKind::RockRoll ? std::vector<std::string>{name, name + "_red"} : std::vector<std::string>{name}) {
      Soup s = loadPart(n);
      CHECK(!s.pos.empty());
      float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f, y1 = -1e9f;
      for (Vector3 p : s.pos) x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), z0 = std::min(z0, p.z), z1 = std::max(z1, p.z), y1 = std::max(y1, p.y);
      float len = obstacleLength(kind);
      CHECK(x0 > -0.5f && x0 < 0.6f && x1 < len + 0.5f && x1 > len - 0.6f);
      CHECK(z0 < -bikeWidth(Bike::Mtb) / 2 + 0.15f && z1 > bikeWidth(Bike::Mtb) / 2 - 0.15f);
      // (The roots' stump stands taller than the roots, beside the trail.)
      if (kind != ObstacleKind::Roots) CHECK(std::fabs(y1 - obstacleHeight(kind)) < 0.08f);
      // The surface along the middle of the trail: the top of the model
      // at each metre of the line.
      for (float x = 1; x < len; x += 1) {
        float top = -1;
        // (Just either side as well: slats and logs have gaps between them.)
        for (float sx : {x - 0.12f, x, x + 0.12f})
        for (size_t i = 0; i + 2 < s.pos.size(); i += 3) {
          // The triangle's height over (x, 0), if it covers that spot.
          Vector3 a = s.pos[i], b = s.pos[i + 1], c = s.pos[i + 2];
          float d = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
          if (std::fabs(d) < 1e-9f) continue;
          float u = ((b.z - c.z) * (sx - c.x) + (c.x - b.x) * (0 - c.z)) / d;
          float v = ((c.z - a.z) * (sx - c.x) + (a.x - c.x) * (0 - c.z)) / d;
          if (u < -1e-4f || v < -1e-4f || u + v > 1.0001f) continue;
          top = std::max(top, u * a.y + v * b.y + (1 - u - v) * c.y);
        }
        if (std::fabs(top - obstacleLift(kind, x)) > 0.05f)
          std::printf("FAIL %s: surface at %.0f m is %.2f, the riding line %.2f\n", n.c_str(), x, top, obstacleLift(kind, x)), failures++;
      }
    }
  }
  CHECK(!loadPart("trail_warn").pos.empty());

  // Rollers come in a range of shapes (Andy, 2026-12-16: the same bump
  // everywhere was obvious), every one rideable: on the trail at both
  // ends, never steeper than the models (0.34 m in a metre), between a
  // low whoop and a big roller, and many different ones.
  {
    std::set<std::vector<float>> shapes;
    int singles = 0, runs = 0;
    for (int v = 1; v <= 400; v++) {
      const std::vector<float>& l = rollerProfile(v);
      CHECK(l.size() >= 5 && l.size() <= 26);
      CHECK(l.front() == 0 && l.back() == 0);
      float top = 0;
      int humps = 0;
      for (size_t i = 0; i + 1 < l.size(); i++) {
        CHECK(std::fabs(l[i + 1] - l[i]) <= 0.34f);
        top = std::max(top, l[i]);
        if (i > 0 && l[i] > l[i - 1] && l[i] >= l[i + 1]) humps++;
      }
      CHECK(top >= 0.15f && top <= 0.6f);
      singles += humps == 1, runs += humps >= 3;
      shapes.insert(l);
      Obstacle o;
      o.kind = ObstacleKind::Rollers, o.variant = v;
      CHECK(obstacleLength(o) == float(l.size() - 1) && obstacleHeight(o) == top);
    }
    CHECK(shapes.size() >= 60);
    CHECK(singles > 40 && runs > 40);
    Obstacle o0;
    o0.kind = ObstacleKind::Rollers;
    CHECK(obstacleLength(o0) == obstacleLength(ObstacleKind::Rollers));
  }

  // The built and natural features: each of many sizes, on the trail at both
  // ends, no bigger than a trail of this grade has (the New Zealand trail
  // design guidelines' grade 4: drops to 0.4 m downhill, steps to 0.2 m up,
  // jumps a metre or so; our drops' lips to 0.5 m over a sloped landing).
  for (int k = int(ObstacleKind::Rollers) + 1; k < kObstacleKinds; k++) {
    const ObstacleKind kind = ObstacleKind(k);
    std::set<std::vector<float>> shapes;
    for (int v = 1; v <= 300; v++) {
      const std::vector<float>& l = featureProfile(kind, v);
      shapes.insert(l);
      const float len = float(l.size() - 1) * kFeatureStep;
      CHECK(len >= 4 && len <= 45);
      CHECK(l.front() == 0 && l.back() == 0);
      float top = 0, step = 0;
      for (size_t i = 0; i < l.size(); i++) top = std::max(top, l[i]), step = std::max(step, i ? std::fabs(l[i] - l[i - 1]) : 0.0f);
      for (float y : l) CHECK(y >= 0);
      switch (kind) {
        case ObstacleKind::RockGarden: CHECK(top == 0); break;
        case ObstacleKind::RockSteps: CHECK(top >= 0.13f && top <= 0.22f); break;
        case ObstacleKind::Drop: CHECK(top >= 0.3f && top <= 0.5f && step >= 0.2f); break;
        case ObstacleKind::NorthShore: CHECK(top >= 0.44f && top <= 1.05f && step <= 0.09f); break;
        default: CHECK(top >= 0.2f && top <= 0.8f && step <= 0.17f); break;
      }
      Obstacle o;
      o.kind = kind, o.variant = v;
      CHECK(obstacleLength(o) == len && std::fabs(obstacleHeight(o) - top) < 1e-6f);
    }
    if (kind != ObstacleKind::RockGarden) CHECK(shapes.size() >= 20);
  }

  // The effort: nothing well before it, the whole bump as the rider gets
  // to it and across it, an easier roll-off after, nothing beyond.
  {
    Obstacle o{ObstacleKind::Logs, 500, obstacleLength(ObstacleKind::Logs), 4.5f};
    CHECK(obstacleGrade(o, 500 - kObstacleLead - 1) == 0);
    CHECK(obstacleGrade(o, 496) > 0.5f * o.bump);
    for (float s = 497; s <= 503; s += 0.5f) CHECK(std::fabs(obstacleGrade(o, s) - o.bump) < 0.01f);
    float low = 0, sum = 0;
    for (float s = 480; s < 540; s += 0.25f) low = std::min(low, obstacleGrade(o, s)), sum += obstacleGrade(o, s) * 0.25f;
    CHECK(std::fabs(low + kObstacleRollOff * o.bump) < 0.01f);
    CHECK(sum > 0);  // more push than rest
    CHECK(obstacleGrade(o, 500 + o.length + kObstacleRunOut + 0.5f) == 0);
    // Long enough to feel on a trainer: the push lasts at least 2 s at 18 km/h.
    float pushed = 0;
    for (float s = 480; s < 540; s += 0.25f) pushed += obstacleGrade(o, s) > 0.5f * o.bump ? 0.25f : 0;
    CHECK(pushed >= 10);
  }

  // Where they go, for every biome and both free rides.
  int stages = 0, placed = 0, kinds[kObstacleKinds] = {};
  for (int b = 0; b < kBiomeCount; b++)
    for (unsigned seed = 1; seed <= 12; seed++)
      for (Mode mode : {Mode::Rolling, Mode::Random, Mode::Climb}) {
        Course c = stageOf(mode, BiomeId(b), seed, Bike::Mtb, kObstaclesFull);
        Road r = buildRoad(c, 160, 160);
        Landform f = planLandform(c, r);
        std::vector<Obstacle> obs = planObstacles(c, r, f), again = planObstacles(c, r, f);
        CHECK(obs.size() == again.size());
        stages++, placed += int(obs.size());
        // Rolling and random stages always have room for a few.
        if (mode != Mode::Climb) CHECK(obs.size() >= 3);
        CHECK(obs.size() <= 45);
        float prevEnd = -1e9f;
        int prevKind = -1;
        for (size_t i = 0; i < obs.size(); i++) {
          const Obstacle& o = obs[i];
          CHECK(o.at == again[i].at && o.kind == again[i].kind);
          CHECK(o.at == std::floor(o.at) && o.length == obstacleLength(o));
          // (Rocks taken downhill ask for nothing.)
          const bool rocks = o.kind == ObstacleKind::RockGarden || o.kind == ObstacleKind::RockSteps;
          CHECK(o.bump == obstacleBump(o.kind) || (o.bump == 0 && rocks && c.gradeAt(o.at + o.length / 2) < 1));
          CHECK(obstacleWeight(BiomeId(b), o.kind) > 0);
          // (Never the same kind twice running, unless the biome has only one.)
          int kindsHere = 0;
          for (int k = 0; k < kObstacleKinds; k++) kindsHere += obstacleWeight(BiomeId(b), ObstacleKind(k)) > 0;
          CHECK(int(o.kind) != prevKind || kindsHere == 1);
          kinds[int(o.kind)]++;
          // Well apart, and clear of both ends of the stage.
          CHECK(o.at - prevEnd >= 26);
          CHECK(o.at > 95 && o.at + o.length < c.length - 80);
          for (float s = o.at - kObstacleLead; s <= o.at + o.length + kObstacleRunOut; s += 1) {
            CHECK(r.at(s).hairpin < 0.02f);
            CHECK(!f.bridgeAt(s, 8));
            CHECK(!(f.at(s) && f.at(s)->kind == Setting::Village));
            const Segment* seg = c.segmentAt(s);
            CHECK(seg && (seg->target == 0 || o.bump == 0));
            CHECK(c.gradeAt(s) + std::max(0.0f, obstacleGrade(o, s)) <= 14.01f);
          }
          // Straight enough for a rigid thing: the trail stays within
          // 20 cm of the line from its start to its end.
          Vector3 p0 = r.at(o.at).pos, p1 = r.at(o.at + o.length).pos;
          float dx = p1.x - p0.x, dz = p1.z - p0.z, len = std::sqrt(dx * dx + dz * dz);
          for (float x = 0; x <= o.length && o.kind < ObstacleKind::Rollers; x += 1) {
            Vector3 p = r.at(o.at + x).pos;
            CHECK(std::fabs((p.x - p0.x) * dz - (p.z - p0.z) * dx) / len < 0.2f);
          }
          if (c.isClimb()) CHECK(std::fabs(o.at - c.summitAt()) > 60);
          prevEnd = o.at + o.length;
          prevKind = int(o.kind);
        }

        // The gentle level: the same things in the same places, half the push.
        Course g = c;
        g.obstacleLevel = kObstaclesGentle;
        std::vector<Obstacle> gentle = planObstacles(g, r, f);
        CHECK(gentle.size() == obs.size());
        for (size_t i = 0; i < gentle.size() && i < obs.size(); i++)
          CHECK(gentle[i].at == obs[i].at && gentle[i].kind == obs[i].kind && std::fabs(gentle[i].bump - 0.5f * obs[i].bump) < 1e-4f);
        // None when switched off, and never on a road bike.
        Course off = c;
        off.obstacleLevel = kObstaclesOff;
        CHECK(planObstacles(off, r, f).empty());
        Course road = c;
        road.bike = Bike::Road;
        CHECK(planObstacles(road, r, f).empty());

        // On the course: the grade carries the effort, the height (and so
        // the climbing) is as it was, and the road is lifted only on them.
        Course with = c;
        addObstacles(with, obs);
        CHECK(with.obstacles.size() == obs.size());
        CHECK(with.height == c.height && with.gain() == c.gain());
        Road lifted = r;
        liftRoad(lifted, with);
        for (const Obstacle& o : obs) {
          float mid = o.at + (o.kind == ObstacleKind::Rollers ? 3 : o.length / 2);
          CHECK(std::fabs(with.gradeAt(o.at + 1) - c.gradeAt(o.at + 1) - o.bump) < 0.01f);
          if (o.bump > 0) CHECK(with.gradeAt(o.at + o.length + 6) < c.gradeAt(o.at + o.length + 6));
          if (&o == obs.data() || o.at - 20 > (&o)[-1].at + (&o)[-1].length + kObstacleRunOut) CHECK(with.gradeAt(o.at - 20) == c.gradeAt(o.at - 20));
          CHECK(std::fabs(lifted.at(mid).pos.y - r.at(mid).pos.y - obstacleLift(o, mid - o.at)) < 1e-3f);
          CHECK(lifted.at(o.at).pos.y == r.at(o.at).pos.y && lifted.at(o.at + o.length).pos.y == r.at(o.at + o.length).pos.y);
          CHECK(std::fabs(lifted.at(o.at - 5).pos.y - r.at(o.at - 5).pos.y - trailRough(with, o.at - 5)) < 1e-3f);
          CHECK(obstacleAt(with, mid) == &with.obstacles[size_t(&o - obs.data())]);
          {
            const Obstacle* before = obstacleAt(with, o.at - 30);
            CHECK(!before || (&o > obs.data() && before->at == (&o)[-1].at));
          }
          // Hills mode sends the trainer the spike, scaled by the difficulty
          // like any other uphill.
          ControlInput in;
          in.course = &with;
          in.s = o.at + 1;
          in.difficulty = 0.5f;
          CHECK(std::fabs(trainerAsk(in).grade - feltGrade(with.gradeAt(in.s), 0.5f)) < 1e-4f);
        }
      }
  // Plenty of them, in sets, and every kind turns up.
  CHECK(placed > stages * 14);
  for (int k = 0; k < kObstacleKinds; k++) CHECK(kinds[k] > 10);
  std::printf("%d stages, %d obstacles:", stages, placed);
  for (int k = 0; k < kObstacleKinds; k++) std::printf(" %s %d,", obstacleName(ObstacleKind(k)), kinds[k]);
  std::printf("\n");

  // A session with target powers has the features to ride, but none that
  // pushes back: nothing to knock the rider off the power they're holding.
  for (Mode mode : {Mode::SweetSpot, Mode::Intervals, Mode::Endurance, Mode::Recovery, Mode::RampTest}) {
    Course c = stageOf(mode, BiomeId::Autumn, 5, Bike::Mtb, kObstaclesFull);
    Road r = buildRoad(c, 160, 160);
    for (const Obstacle& o : planObstacles(c, r, planLandform(c, r))) {
      const Segment* seg = c.segmentAt(o.at);
      CHECK(seg && (seg->target == 0 || o.bump == 0));
      for (float s = o.at - kObstacleLead; s <= o.at + o.length + kObstacleRunOut; s += 1) {
        const Segment* sg = c.segmentAt(s);
        CHECK(!sg || sg->target == 0 || obstacleGrade(o, s) == 0);
      }
    }
  }

  // The sound's trigger: once as each is reached, not for those already
  // behind when the ride picks the stage up part way along.
  {
    Course c;
    c.obstacles = {{ObstacleKind::Logs, 200, 4, 4.5f}, {ObstacleKind::Roots, 500, 6, 3}};
    ObstacleWatch w;
    CHECK(!w.update(c, 10) && !w.update(c, 199.9f));
    const Obstacle* hit = w.update(c, 200.2f);
    CHECK(hit && hit->kind == ObstacleKind::Logs);
    CHECK(!w.update(c, 200.4f) && !w.update(c, 499));
    hit = w.update(c, 500.5f);
    CHECK(hit && hit->kind == ObstacleKind::Roots);
    CHECK(!w.update(c, 900));
    w.newStage();
    CHECK(!w.update(c, 300));  // joined past the first
    CHECK(w.update(c, 501));
  }

  if (failures) return std::printf("%d failures\n", failures), 1;
  std::printf("ok\n");
  return 0;
}

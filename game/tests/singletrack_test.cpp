// A mountain bike's singletrack: a line worn a foot wide, weaving through
// the trees, with the woods and the undergrowth right up to it but never
// in the rider's way, and the land never lapping over it. On real stages,
// no window or GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "biome.h"
#include "camera.h"
#include "course.h"
#include "meshes.h"
#include "obstacle.h"
#include "scenery.h"
#include "stage.h"
#include "terrain.h"
#include "trail_wear.h"
#include "workout.h"

static int failures = 0;
#define CHECK(c, ...)                                 \
  do {                                                \
    if (!(c)) {                                       \
      std::printf("FAIL line %d: %s  ", __LINE__, #c); \
      std::printf(__VA_ARGS__);                       \
      std::printf("\n");                              \
      failures++;                                     \
    }                                                 \
  } while (0)

// How far (x, z) is from the trail's centre line: every metre of it looked at.
static float trailDistance(const Road& r, float x, float z) {
  float best = 1e9f;
  for (size_t i = 0; i + 1 < r.pts.size(); i++) {
    Vector3 a = r.pts[i].pos, b = r.pts[i + 1].pos;
    float abx = b.x - a.x, abz = b.z - a.z;
    float f = std::clamp(((x - a.x) * abx + (z - a.z) * abz) / std::max(1e-6f, abx * abx + abz * abz), 0.0f, 1.0f);
    best = std::min(best, std::hypot(x - a.x - abx * f, z - a.z - abz * f));
  }
  return best;
}

static std::unique_ptr<Stage> stageFor(int biome, int bike, unsigned seed, float density = 1) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = biome + 1;
  spec.bike = bike;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0, true, density);
}

int main() {
  preloadParts();

  // Narrow: a line about a foot wide, not a track you could drive down.
  CHECK(bikeWidth(Bike::Mtb) <= 0.35f, "the trail is %.2f m wide", bikeWidth(Bike::Mtb));
  CHECK(kTrailLine >= 0.2f && kTrailLine <= 0.32f, "its worn line is %.2f m", kTrailLine);
  CHECK(bikeWidth(Bike::Road) > 5, "the road is still a road");
  for (const char* m : {"fern_0", "fern_1", "bracken_0", "bracken_1", "tuft_0", "tuft_1", "drygrass_0", "drygrass_1", "stump"})
    CHECK(hasPart(m), "model %s", m);

  // The trail's wear (trail_wear.h, drawn per pixel): bare on the line,
  // the land's own well before the ribbon's edges (which carry the land's
  // look exactly), and ragged, not one even width.
  {
    float lo = 1e9f, hi = 0;
    for (int i = 0; i < 4000; i++) {
      const float x = 0.37f * float(i), z = 11.0f + 0.53f * float(i % 97);
      for (float wet : {0.0f, 1.0f}) {
        CHECK(trailBare(0.0f, x, z, wet) > 0.95f, "bare on the line at %.1f %.1f: %.2f", x, z, trailBare(0.0f, x, z, wet));
        for (float side : {-1.0f, 1.0f})
          CHECK(trailBare(side * (kTrailWearReach + kTrailWearWet * wet), x, z, wet) < 0.001f, "worn past its reach at %.1f %.1f", x, z);
      }
      // (Where the wear ends on the right, dry.)
      float edge = 0;
      for (float o = 0; o < kTrailWearReach; o += 0.01f)
        if (trailBare(o, x, z, 0) > 0.5f) edge = o;
      lo = std::min(lo, edge), hi = std::max(hi, edge);
    }
    CHECK(hi - lo > 0.25f, "the worn edge wanders only %.2f..%.2f m", lo, hi);
  }
  // Each biome's trail (GroundLook trailWidth ..): never worn past its
  // reach (the ribbon is laid past it), wider and narrower along the way
  // where it swells, and with second lines beside it where it braids.
  for (int b = 0; b < kBiomeCount; b++) {
    const GroundLook& g = biome(BiomeId(b)).light.ground;
    const TrailShape shape{g.trailWidth, g.trailSwell, g.trailBraid};
    const float reach = trailReach(shape);
    CHECK(reach < 2.2f, "%s: the trail's wear reaches %.2f m", biome(BiomeId(b)).key, reach);
    float lo = 1e9f, hi = 0;
    int braided = 0;
    for (int i = 0; i < 6000; i++) {
      const float x = 0.61f * float(i), z = 5.0f + 0.29f * float(i % 211);
      for (float wet : {0.0f, 1.0f})
        for (float side : {-1.0f, 1.0f})
          CHECK(trailBare(side * (reach + kTrailWearWet * wet), x, z, wet, 0, shape) < 0.001f, "%s: worn past its reach at %.1f %.1f",
                biome(BiomeId(b)).key, x, z);
      float edge = 0;
      bool gap = false, beyond = false;
      for (float o = 0; o < reach; o += 0.01f) {
        const float v = trailBare(o, x, z, 0, 0, shape);
        if (v > 0.5f && !gap) edge = o;
        if (v < 0.1f && o > edge) gap = true;
        if (gap && v > 0.6f) beyond = true;
      }
      lo = std::min(lo, edge), hi = std::max(hi, edge);
      braided += beyond;
    }
    if (shape.swell >= 0.4f) CHECK(hi > 0.45f, "%s: the trail never widens (%.2f m at most)", biome(BiomeId(b)).key, hi);
    if (shape.braid >= 0.2f) CHECK(braided > 30, "%s: only %d second lines", biome(BiomeId(b)).key, braided);
  }

  int woodsStages = 0;
  for (int b = 0; b < kBiomeCount; b++) {
    auto st = stageFor(b, 1, 7);
    const Road& road = st->road;
    const Terrain& t = *st->terrain;
    const char* key = biome(BiomeId(b)).key;
    CHECK(road.width <= 0.35f, "%s: road width %.2f", key, road.width);

    // Nothing in the rider's way: every tree near the trail stands clear
    // of it by more than its trunk or low boughs reach.
    float nearest = 1e9f;
    for (const Scenery::Tree& tr : st->scenery.trees) {
      float d = trailDistance(road, tr.pos.x, tr.pos.z);
      nearest = std::min(nearest, d - tr.girth);
      CHECK(d >= kTrailClear + tr.girth - 0.02f, "%s: a tree %.2f m from the trail reaches %.2f m", key, d, tr.girth);
    }
    // The undergrowth crowds the line all the way along.
    CHECK(st->scenery.undergrowth > st->course.length * 0.4f, "%s: %d plants along %.0f m", key, st->scenery.undergrowth,
          st->course.length);

    // The land never laps over the worn line, and meets the trail's edges
    // a few centimetres down: the trail lies in the ground, not on a bank.
    // Across it the ground leans with the hillside (Terrain::crossFall), and
    // the trail with it.
    int buried = 0, banked = 0, n = 0;
    float maxFall = 0;
    for (float s = 5; s < st->course.length - 5; s += 2.5f) {
      if (t.form.bridgeAt(s, 3)) continue;
      RoadPoint rp = road.at(s);
      // (On a berm it rides up on the bend's own heaped earth: trail_earth_test.)
      if (t.earth().lift(s) > 0 || obstacleAt(st->course, s)) continue;
      // (Obstacles lift the trail over the land: ramps, rock rolls.)
      if (std::fabs(rp.pos.y - road.at(s - 1).pos.y) > 0.06f || std::fabs(road.at(s + 1).pos.y - rp.pos.y) > 0.06f) continue;
      float fall = t.crossFall(s);
      maxFall = std::max(maxFall, std::fabs(fall));
      for (float off : {-1.5f, -0.5f, -0.15f, 0.0f, 0.15f, 0.5f, 1.5f}) {
        float h = t.heightAt(rp.pos.x + rp.right.x * off, rp.pos.z + rp.right.z * off) - rp.pos.y - fall * off;
        if (std::fabs(off) < 0.2f) buried += h > 0.005f;
        // (Inside a tight hairpin the land's 3 m grid can't follow the lean a stride out.)
        if (rp.hairpin > 0.02f && std::fabs(off) > 1) continue;
        banked += std::fabs(h + kTrailSink) > 0.06f;
        n++;
      }
    }
    CHECK(buried <= n / 2000, "%s: the land is over the trail at %d of %d points", key, buried, n);
    CHECK(banked < n / 50, "%s: the land doesn't meet the trail at %d of %d points", key, banked, n);
    CHECK(maxFall <= kTrailMaxFall + 1e-4f, "%s: the trail leans %.3f", key, maxFall);
    CHECK(maxFall > 0.03f, "%s: the trail never leans with the land (%.3f at most)", key, maxFall);

    // In the woods the trees close in: a wall of trunks within a few
    // metres on both sides, several times what open trail has.
    float woodsLen = 0, openLen = 0;
    int woodsTrees = 0, openTrees = 0;
    for (const Stretch& s : t.form.stretches)
      if (s.kind == Setting::Woods) woodsLen += s.to - s.from - 140;  // (less the 70 m it fades in and out over)
    for (const Scenery::Tree& tr : st->scenery.trees) {
      if (trailDistance(road, tr.pos.x, tr.pos.z) > 7) continue;
      float s = t.roadSAt(tr.pos.x, tr.pos.z);
      if (t.form.weight(Setting::Woods, s) > 0.99f) woodsTrees++;
      else if (!t.form.at(s)) openTrees++;
    }
    for (float s = 0; s < st->course.length; s += 1) openLen += t.form.at(s) ? 0 : 1;
    std::printf("%-8s %4zu trees by the trail (nearest clears it by %.2f m), %5d undergrowth; woods %.0f m: %.0f trees per 100 m, open %.0f\n",
                key, st->scenery.trees.size(), nearest - kTrailClear, st->scenery.undergrowth, woodsLen,
                woodsLen > 0 ? woodsTrees * 100 / woodsLen : 0.0f, openLen > 0 ? openTrees * 100 / openLen : 0.0f);
    if (woodsLen > 100) {
      woodsStages++;
      CHECK(woodsTrees * 100 / woodsLen > 22, "%s: %.0f trees per 100 m of woods", key, woodsTrees * 100 / woodsLen);
    }

    // Low quality thins the trees and the undergrowth.
    if (b == int(BiomeId::Autumn)) {
      auto low = stageFor(b, 1, 7, 0.65f);
      CHECK(low->scenery.undergrowth < st->scenery.undergrowth * 0.8f, "Low: %d plants against %d", low->scenery.undergrowth,
            st->scenery.undergrowth);
      CHECK(low->scenery.trees.size() < st->scenery.trees.size() * 0.85f, "Low: %zu trees against %zu", low->scenery.trees.size(),
            st->scenery.trees.size());
    }
  }
  CHECK(woodsStages >= 3, "%d of the biomes' stages had woods to ride through", woodsStages);

  // A road keeps its verge: no trees or undergrowth planted this way, and
  // its level shelf: the land 12 cm under the tarmac's edge, no lean.
  {
    auto st = stageFor(int(BiomeId::Autumn), 0, 7);
    CHECK(st->scenery.trees.empty() && st->scenery.undergrowth == 0, "a road has %zu trailside trees, %d plants",
          st->scenery.trees.size(), st->scenery.undergrowth);
    const Terrain& t = *st->terrain;
    int off = 0, n = 0;
    for (float s = 5; s < st->course.length - 5; s += 5) {
      CHECK(t.crossFall(s) == 0, "a road leans %.3f at %.0f m", t.crossFall(s), s);
      if (t.form.bridgeAt(s, 3)) continue;
      RoadPoint rp = st->road.at(s);
      for (float o : {-2.5f, 2.5f}) {
        float h = t.heightAt(rp.pos.x + rp.right.x * o, rp.pos.z + rp.right.z * o) - rp.pos.y;
        off += std::fabs(h + 0.12f) > 0.1f;
        n++;
      }
    }
    CHECK(off < n / 50, "the road's verge is off level at %d of %d points", off, n);
  }

  // Winding, the way real singletrack winds (measured from OpenStreetMap
  // over Glentress, Coed y Brenin and Cannock Chase: road.cpp): straights
  // and bends of every kind, not a steady weave. About half of it is
  // straight, in runs of a few tens of metres; it changes the way it bends
  // every 30-50 m; it has tight turns as well as sweepers and kinks; and it
  // never rocks the rider from lean to lean every few metres.
  {
    float total = 0, straight = 0, longest = 0;
    int flips = 0, rocks = 0, tight = 0, runs = 0;
    for (unsigned seed = 1; seed <= 6; seed++) {
      Course c = makeCourse("w", {{2500, 1.5f, "", false}}, 0, seed);
      c.bike = Bike::Mtb;
      c.roadWidth = bikeWidth(Bike::Mtb);
      Road r = buildRoad(c);
      auto heading = [&](size_t i) { return std::atan2(r.pts[i].forward.z, r.pts[i].forward.x); };
      auto wrap = [](float a) { return std::remainder(a, 2 * PI); };
      // Curvature over 8 m, radians per metre (+ right).
      std::vector<float> k(r.pts.size(), 0);
      for (size_t i = 4; i + 4 < r.pts.size(); i++) k[i] = wrap(heading(i + 4) - heading(i - 4)) / 8;
      int sign = 0, run = 0;
      long lastPeak = -1000;
      for (size_t i = 4; i + 4 < r.pts.size(); i++) {
        total += 1;
        bool flat = std::fabs(k[i]) < 1.0f / 120;
        if (flat) run++;
        if (!flat || i + 5 == r.pts.size()) {
          if (run >= 10) straight += float(run), runs++, longest = std::max(longest, float(run));
          run = 0;
        }
        int sg = k[i] > 1.0f / 60 ? 1 : k[i] < -1.0f / 60 ? -1 : 0;
        if (sg && sign && sg != sign) {
          flips++;
          if (long(i) - lastPeak < 10) rocks++;  // leant one way, then the other within 10 m
        }
        if (sg) sign = sg, lastPeak = long(i);
        // A tight turn: over 60 degrees within 25 m, outside a stack of switchbacks.
        if (i + 25 < r.pts.size() && r.pts[i].hairpin < 0.02f && std::fabs(wrap(heading(i + 25) - heading(i))) > 60 * DEG2RAD) tight++, i += 25;
      }
    }
    float share = straight / total, every = total / std::max(1, flips), perKm = float(tight) / (total / 1000);
    std::printf("winding: %.0f%% straight in runs of %.0f m on average (longest %.0f m), a change of bend every %.0f m, %.1f tight turns per km, %d quick rocks\n",
                share * 100, straight / std::max(1, runs), longest, every, perKm, rocks);
    CHECK(share > 0.35f && share < 0.68f, "%.0f%% straight", share * 100);
    CHECK(straight / std::max(1, runs) > 15 && straight / std::max(1, runs) < 50, "straights of %.0f m on average", straight / std::max(1, runs));
    CHECK(longest < 220, "a straight of %.0f m", longest);
    CHECK(every > 30 && every < 100, "a change of bend every %.0f m", every);
    CHECK(perKm > 1.5f, "%.1f tight turns per km", perKm);
  }

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("singletrack: all passed\n");
  return failures ? 1 : 0;
}

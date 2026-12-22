// What the road passes through (landform.h): the plan for a stage's
// stretches and streams, and the land each one makes. No window or GPU.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "biome.h"
#include "course.h"
#include "landform.h"
#include "road.h"
#include "terrain.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)

static Course courseFor(BiomeId biome, unsigned seed, Bike bike = Bike::Road, bool hilly = false) {
  std::vector<Segment> segs = {{900, 1, "", false}, {900, 3, "", false}, {800, -2.5f, "", false}, {900, 0.5f, "", false}};
  if (hilly) segs = {{700, 1, "", false}, {1600, 8, "", true}, {700, -3, "", false}, {600, 0, "", false}};
  Course c = makeCourse("t", segs, 0, seed);
  c.biome = biome;
  c.bike = bike;
  c.roadWidth = bikeWidth(bike);
  return c;
}

// The land's height beside the road at s, `off` metres to the right (negative: left), over the road's.
static float beside(const Terrain& t, const Road& r, float s, float off) {
  RoadPoint rp = r.at(s);
  return t.heightAt(rp.pos.x + rp.right.x * off, rp.pos.z + rp.right.z * off) - rp.pos.y;
}

// The most the road strays off the line through bridge b's ends (with banks).
static float bridgeBend(const Road& r, const Bridge& b) {
  const float a = b.from - kBridgeBank, z = b.to + kBridgeBank;
  Vector3 pa = r.at(a).pos, pz = r.at(z).pos;
  Vector3 chord = Vector3Normalize({pz.x - pa.x, 0, pz.z - pa.z});
  float worst = 0;
  for (float q = a; q <= z; q += 0.5f) {
    Vector3 p = r.at(q).pos;
    worst = std::max(worst, std::fabs((p.x - pa.x) * -chord.z + (p.z - pa.z) * chord.x));
  }
  return worst;
}

static void testStraightBridges() {
  // Straightened, a bridge's road is a straight line (to the centimetre),
  // and eases back to its own line without turning harder than the road
  // already does somewhere (buildStage then shapes the land with this plan).
  int n = 0;
  float before = 0, after = 0, turn = 0;
  for (int k = 0; k < kBiomeCount; k++)
    for (unsigned seed = 1; seed <= 12; seed++)
      for (Bike bike : {Bike::Road, Bike::Mtb}) {
        Course c = courseFor(BiomeId(k), seed, bike, false);
        Road r = buildRoad(c, 160, 160);
        Landform f = planLandform(c, r);
        if (f.bridges.empty()) continue;
        for (const Bridge& b : f.bridges) before = std::max(before, bridgeBend(r, b));
        float turn0 = 0;
        for (size_t i = 1; i < r.pts.size(); i++)
          turn0 = std::max(turn0, std::acos(std::clamp(Vector3DotProduct(r.pts[i].forward, r.pts[i - 1].forward), -1.0f, 1.0f)));
        straightenBridges(r, f);
        for (const Bridge& b : f.bridges) {
          n++, after = std::max(after, bridgeBend(r, b));
        }
        float turn1 = 0;
        for (size_t i = 1; i < r.pts.size(); i++)
          turn1 = std::max(turn1, std::acos(std::clamp(Vector3DotProduct(r.pts[i].forward, r.pts[i - 1].forward), -1.0f, 1.0f)));
        // Easing onto the straight never turns harder than the road already does elsewhere (with a little slack).
        if (!(turn1 <= turn0 * 1.25f + 0.01f)) std::printf("  %s seed %u %s: turn %.3f -> %.3f\n", biome(BiomeId(k)).key, seed, bike == Bike::Mtb ? "mtb" : "road", turn0, turn1);
        CHECK(turn1 <= turn0 * 1.25f + 0.01f);
        turn = std::max(turn, turn1 - turn0);
      }
  std::printf("bridges: %d, worst bend %.2f m before, %.3f m after; sharpest turn up by %.3f rad/m\n", n, before, after, turn);
  CHECK(n > 50);
  CHECK(after < 0.02f);
}

int main() {
  testStraightBridges();
  // The plan: the same every time; stretches in order, apart, on the
  // course and long enough to be somewhere; never the same setting twice
  // running; only what the biome has; none in a stack of hairpins.
  std::map<int, int> seen[kBiomeCount];
  int openStages = 0, stages = 0, bridges = 0, bridged = 0, rivers = 0, rivered = 0, canyonRivers = 0;
  float inSetting = 0, total = 0;
  for (int k = 0; k < kBiomeCount; k++)
    for (unsigned seed = 1; seed <= 40; seed++)
      for (Bike bike : {Bike::Road, Bike::Mtb}) {
        Course c = courseFor(BiomeId(k), seed, bike, seed % 4 == 0);
        Road r = buildRoad(c, 160, 160);
        Landform f = planLandform(c, r), again = planLandform(c, r);
        CHECK(f.stretches.size() == again.stretches.size() && f.bridges.size() == again.bridges.size());
        CHECK(f.open == again.open && f.openDir == again.openDir);
        CHECK(f.open >= 0 && f.open <= 1 && f.relief > 0.7f && f.relief < 1.4f);
        stages++, openStages += f.open > 0;
        total += c.length;
        float prevEnd = 0;
        Setting prev = Setting::Open;
        for (const Stretch& st : f.stretches) {
          CHECK(st.kind != Setting::Open);
          CHECK(st.from >= prevEnd + 100 || prevEnd == 0);
          CHECK(st.from > 0 && st.to < c.length && st.to - st.from >= 219);
          CHECK(st.kind != prev);
          CHECK(settingWeight(BiomeId(k), st.kind) > 0);
          CHECK(st.side == 1 || st.side == -1);
          // (But a trail may be folded for the fun of it through a wood.)
          for (float s = st.from; s <= st.to; s += 5) CHECK(r.at(s).hairpin < 0.02f || (r.at(s).played && st.kind == Setting::Woods));
          // The setting is all there in the middle and gone at the ends.
          CHECK(f.weight(st.kind, (st.from + st.to) / 2) > 0.99f);
          CHECK(f.weight(st.kind, st.from + 1) < 0.05f && f.weight(st.kind, st.to - 1) < 0.05f);
          CHECK(f.weight(st.kind, st.from - 5) == 0);
          CHECK(f.at((st.from + st.to) / 2) == &st);
          seen[k][int(st.kind)]++;
          inSetting += st.to - st.from;
          prev = st.kind, prevEnd = st.to;
        }
        bridged += !f.bridges.empty();
        for (const Bridge& b : f.bridges) {
          bridges++;
          CHECK(b.from < b.at && b.at < b.to && b.to - b.from < 68 && b.to - b.from > 2 * b.bed);
          CHECK(b.from > 60 && b.to < c.length - 60);
          CHECK(f.bridgeAt(b.at) == &b && !f.bridgeAt(b.from - 5) && f.bridgeAt(b.from - 5, 6) == &b);
          CHECK(std::fabs(Vector3Length(b.dir) - 1) < 1e-3f && b.dir.y == 0);
          CHECK(b.up >= 80 && b.down >= 80);
          for (float s = b.from; s <= b.to; s += 2) CHECK(r.at(s).hairpin < 0.02f);
          // Not in a village street, a gorge or along a ridge.
          if (const Stretch* st = f.at(b.at))
            CHECK(st->kind == Setting::Balcony || st->kind == Setting::Woods);
          // The gully: full depth on the stream's line by the road, nothing outside it or past its ends.
          CHECK(std::fabs(b.cut(b.centre.x, b.centre.z) - b.depth) < 1e-3f);
          Vector3 side{-b.dir.z, 0, b.dir.x};
          CHECK(b.cut(b.centre.x + side.x * (b.half + 0.1f), b.centre.z + side.z * (b.half + 0.1f)) == 0);
          CHECK(b.cut(b.centre.x + b.dir.x * (b.down + 1), b.centre.z + b.dir.z * (b.down + 1)) == 0);
          CHECK(b.cut(b.centre.x - b.dir.x * (b.up + 1), b.centre.z - b.dir.z * (b.up + 1)) == 0);
          // The road comes nowhere near the stream but at the bridge.
          for (float s = r.first(); s < r.last(); s += 3) {
            if (s > b.from - 12 && s < b.to + 12) continue;
            Vector3 p = r.at(s).pos;
            float worst = 0;
            for (float o : {-r.width / 2 - 6, 0.0f, r.width / 2 + 6}) {
              Vector3 q = Vector3Add(p, Vector3Scale(r.at(s).right, o));
              worst = std::max(worst, b.cut(q.x, q.z));
            }
            if (worst > 0.5f) std::printf("biome %d seed %u: stream %.0f meets the road again at %.0f (%.1f m)\n", k, seed, b.at, s, worst);
            CHECK(worst <= 0.5f);
          }
        }
        // Rivers: beside their stretch, below the road, running downhill,
        // and clear of the road everywhere (its water and its banks).
        rivered += !f.rivers.empty();
        for (const River& rv : f.rivers) {
          rivers++;
          canyonRivers += BiomeId(k) == BiomeId::Canyon;
          CHECK(rv.to > rv.from + 250 && rv.path.size() > 60 && rv.half > 2.5f && rv.bank > 6);
          for (size_t i = 1; i < rv.path.size(); i++) CHECK(rv.path[i].y <= rv.path[i - 1].y);
          for (float s = rv.from; s <= rv.to; s += 10) {
            RoadPoint rp = r.at(s);
            float across, wy;
            CHECK(rv.nearest(rp.pos.x, rp.pos.z, 1e9f, &across, &wy));
            CHECK(wy < rp.pos.y - 1.5f);
            // In sight of the road all along: its water within 40 m.
            CHECK(across - rv.half < 40);
          }
          for (float s = r.first(); s < r.last(); s += 3) {
            Vector3 p = r.at(s).pos;
            float across, wy;
            if (rv.nearest(p.x, p.z, rv.half + rv.bank + r.width / 2 + 2, &across, &wy))
              std::printf("biome %d seed %u: river at %.0f meets the road at %.0f (%.1f m)\n", k, seed, rv.from, s, across), failures++;
          }
        }
      }
  // Every setting a biome has turns up; a fair share of the road is in one
  // and a fair share is open; some stages are open-sided and some closed;
  // most stages have a stream to cross.
  for (int k = 0; k < kBiomeCount; k++)
    for (int s = 1; s < kSettings; s++) {
      if (settingWeight(BiomeId(k), Setting(s)) > 0 && seen[k][s] == 0) std::printf("biome %d never has %s\n", k, settingName(Setting(s)));
      CHECK((settingWeight(BiomeId(k), Setting(s)) > 0) == (seen[k][s] > 0));
    }
  CHECK(settingWeight(BiomeId::Coast, Setting::Gorge) == 0 && settingWeight(BiomeId::Canyon, Setting::Woods) == 0);
  if (getenv("DEBUG_LAND"))
    std::printf("%.0f%% of the road in a setting, %d of %d stages open, %d bridges on %d stages\n", 100 * inSetting / total,
                openStages, stages, bridges, bridged);
  CHECK(inSetting > 0.25f * total && inSetting < 0.7f * total);
  CHECK(openStages > stages * 0.35f && openStages < stages * 0.75f);
  CHECK(bridged > stages * 0.6f);
  CHECK(bridges < stages * 3);
  // Rivers: on some stages, not most; the canyon has its own.
  if (getenv("DEBUG_LAND")) std::printf("%d rivers on %d stages (%d in the canyon)\n", rivers, rivered, canyonRivers);
  CHECK(rivered > stages / 8 && rivered < stages * 0.7f && canyonRivers > 0);

  // The open side: full mountains away from it, lower towards it.
  {
    Landform f;
    f.open = 0.8f, f.openDir = 1.0f;
    CHECK(std::fabs(f.mountains(std::cos(1.0f), std::sin(1.0f)) - 0.2f) < 1e-3f);
    CHECK(f.mountains(-std::cos(1.0f), -std::sin(1.0f)) == 1);
    f.open = 0;
    CHECK(f.mountains(1, 0) == 1);
  }

  // The land each setting makes, on real stages.
  int found[kSettings] = {}, decks = 0, streams = 0, trailSides = 0, trailLost = 0;
  for (int k = 0; k < kBiomeCount; k++)
    for (unsigned seed : {3u, 11u, 12u, 2u, 5u, 9u}) {
      Bike bike = seed == 3 || seed == 11 ? Bike::Road : Bike::Mtb;
      Course c = courseFor(BiomeId(k), seed, bike);
      Road r = buildRoad(c, 160, 160);
      Terrain t(c, r);
      const float hw = r.width / 2;
      for (const Stretch& st : t.form.stretches) {
        found[int(st.kind)]++;
        // Through the full part of the stretch (it eases in and out over 70 m).
        int n = 0, upOk = 0, downOk = 0, wallOk = 0, seeOver = 0, fallOk = 0, levelOk = 0;
        for (float s = st.from + 80; s <= st.to - 80; s += 20) {
          if (t.form.bridgeAt(s, 25)) continue;
          n++;
          float own = float(st.side);
          upOk += beside(t, r, s, own * 70) > 12;
          downOk += beside(t, r, s, -own * 70) < 4;
          wallOk += beside(t, r, s, own * 45) > 25 && beside(t, r, s, -own * 30) > 5;
          // The land on the lower side stays under a line 36 degrees down
          // (set for the diorama camera, since dropped; kept as the
          // gorge's shape).
          bool clear = true;
          for (float d = hw + 4; d < 120; d += 6) clear &= beside(t, r, s, -own * d) < 0.72f * d;
          seeOver += clear;
          fallOk += beside(t, r, s, 70) < 5 && beside(t, r, s, -70) < 5;
          levelOk += std::fabs(beside(t, r, s, 18)) < 2.5f && std::fabs(beside(t, r, s, -18)) < 2.5f;
        }
        if (n == 0) continue;
        auto most = [&](int ok) { return ok >= n * (bike == Bike::Mtb ? 0.6f : 0.7f); };  // (a trail winds about on it)
        // (By the sea the hillside may itself run down into the water at the block's edge.)
        if (st.kind == Setting::Balcony && !((most(upOk) || biome(BiomeId(k)).sea) && most(downOk)))
          std::printf("  balcony %s seed %u %s %.0f-%.0f: up %d, down %d of %d\n", biome(BiomeId(k)).key, seed, bike == Bike::Mtb ? "mtb" : "road", st.from, st.to, upOk, downOk, n);
        // (A trail turns this way and that along its hillside, so that now and
        // then "beside it" is along the slope for most of a stretch: few of them.)
        if (st.kind == Setting::Balcony) {
          const bool good = (most(upOk) || biome(BiomeId(k)).sea) && most(downOk);
          if (bike == Bike::Mtb) trailSides++, trailLost += !good;
          else CHECK(good);
        }
        if (st.kind == Setting::Gorge && !(most(wallOk) && most(seeOver)))
          std::printf("  gorge %s seed %u %s %.0f-%.0f: walls %d, see over %d of %d\n", biome(BiomeId(k)).key, seed, bike == Bike::Mtb ? "mtb" : "road", st.from, st.to, wallOk, seeOver, n);
        if (st.kind == Setting::Gorge) CHECK(most(wallOk) && most(seeOver));
        if (st.kind == Setting::Ridge) CHECK(most(fallOk));
        if (st.kind == Setting::Village) CHECK(most(levelOk));
      }
      for (const Bridge& b : t.form.bridges) {
        decks++;
        // Under the deck the stream's bed is well below the road, the
        // road meets the ground again at both ends, and the gully shows on
        // the map the scenery colours and plants by.
        CHECK(beside(t, r, b.at, 0) < -0.6f * b.depth);
        CHECK(std::fabs(beside(t, r, b.from - 3, 0)) < 0.8f && std::fabs(beside(t, r, b.to + 3, 0)) < 0.8f);
        Vector3 p = r.at(b.at).pos;
        CHECK(t.gullyAt(p.x, p.z) > 0.6f);
        CHECK(t.gullyAt(p.x + b.dir.x * 40, p.z + b.dir.z * 40) > 0.5f);
        CHECK(std::fabs(t.roadSAt(p.x, p.z) - b.at) < 8);
        streams += t.waterVertexCount() > t.waterSheetVertexCount();
      }
      // Off the bridges the road lies on the land, whatever it passes through.
      float worst = 0;
      for (float s = 0; s < c.length; s += 10)
        if (!t.form.bridgeAt(s, 1)) worst = std::max(worst, std::fabs(beside(t, r, s, 0)));
      if (worst >= 0.6f) std::printf("biome %d seed %u: road %.2f m off the ground\n", k, seed, worst);
      CHECK(worst < 0.6f);
      // And the land never comes up over the road's surface, edge to edge,
      // however steep the wall beside it.
      float over = 0, overAt = 0;
      for (float s = 0; s < c.length; s += 3) {
        if (t.form.bridgeAt(s, 1)) continue;
        for (float o : {-hw, -hw * 0.6f, 0.0f, hw * 0.6f, hw})
          if (beside(t, r, s, o) > over) over = beside(t, r, s, o), overAt = s;
      }
      // (Round a trail's tightest hairpins the land's 3 m grid cuts the corner
      // by a few centimetres more; the ride's line is kept over it: buildStage.)
      const float most = r.width < 1 ? 0.08f : 0.05f;
      if (over >= most) std::printf("biome %d seed %u: land %.2f m over the road at %.0f\n", k, seed, over, overAt);
      CHECK(over < most);
      // A dry wash under the canyon's bridges, running water everywhere
      // else; the canyon's only water is a river (if it has one).
      if (BiomeId(k) == BiomeId::Canyon && t.form.rivers.empty()) CHECK(t.waterVertexCount() == 6);
      if (BiomeId(k) == BiomeId::Canyon) {
        // And no setting's drop makes a lake there.
        int wet = 0, n = 0;
        for (float x = t.minX + 60; x < t.maxX - 60; x += 12)
          for (float z = t.minZ + 60; z < t.maxZ - 60; z += 12) wet += t.heightAt(x, z) < t.waterY, n++;
        CHECK(wet < n / 100 + 1);
      }
    }
  for (int s = 1; s < kSettings; s++) CHECK(found[s] > 0);  // (woods and villages make no landform of their own)
  CHECK(decks > 10 && streams > decks / 2);
  std::printf("%d of %d trails along a hillside lose it\n", trailLost, trailSides);
  CHECK(trailSides > 30 && trailLost * 10 <= trailSides);

  if (failures) std::printf("%d check(s) failed\n", failures);
  else std::printf("landform_test: all passed\n");
  return failures ? 1 : 0;
}

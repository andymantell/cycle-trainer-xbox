// What makes each of the later biomes itself, on real stages built as the
// game builds them (no window): the shape its land takes, and the things
// that stand on it, on a road bike and on a mountain bike.
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "biome.h"
#include "material.h"
#include "obstacle.h"
#include "profile.h"
#include "shapes.h"
#include "stage.h"

static int failures = 0;
#define CHECK(cond, ...)                                 \
  do {                                                   \
    if (!(cond)) {                                       \
      failures++;                                        \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

namespace {

// How many models whose name starts with `prefix` stand on the stage.
int count(const Scenery& s, const std::string& prefix) {
  int n = 0;
  for (auto& [name, k] : s.placed)
    if (name.rfind(prefix, 0) == 0) n += k;
  return n;
}

std::unique_ptr<Stage> stageIn(BiomeId b, Bike bike, unsigned seed, Mode mode = Mode::Rolling) {
  WorkoutSpec spec = defaultSpec(mode);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = bike == Bike::Mtb ? 1 : 0;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

void testEveryBiome() {
  for (int k = 0; k < kBiomeCount; k++) {
    const Biome& b = biome(BiomeId(k));
    CHECK(b.trailDirt.a == 255 && b.trailWorn.a == 255, "%s: a trail has its colours", b.key);
    CHECK(b.light.haze > 0.3f && b.light.haze < 4, "%s: haze %.2f", b.key, b.light.haze);
  }
}

void testDunes() {
  // The Schoorl dunes: grown-over ridges and knolls, tens of metres high
  // in places, never below the sand they stand on and never a cliff.
  float lo = 1e9f, hi = -1e9f, steep = 0;
  for (float a = 0; a < 4000; a += 1)
    for (int dir = 0; dir < 2; dir++) {
      float dx = dir ? 0.36f : 0.93f, dz = dir ? 0.93f : -0.36f;  // across the ridges and along them
      float x = dx * a, z = dz * a;
      float h = duneHeight(x, z, 5), next = duneHeight(x + dx, z + dz, 5);
      lo = std::min(lo, h), hi = std::max(hi, h), steep = std::max(steep, std::fabs(next - h));
    }
  CHECK(lo >= 0 && hi > 18 && hi < 45, "dunes from %.1f to %.1f m", lo, hi);
  CHECK(steep < 1.2f, "steep in places, but no cliff: %.2f m/m", steep);

  const Biome& B = biome(BiomeId::Dunes);
  CHECK(B.dunes && B.oasis <= 0, "dunes, and trees on them");
  int roots = 0, snags = 0, buckthorn = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {3u, 7u}) {
      auto st = stageIn(BiomeId::Dunes, bike, seed);
      const Terrain& t = *st->terrain;
      const Scenery& s = st->scenery;
      // Away from the road the land goes up and down far more than the road does.
      float rough = 0;
      int n = 0;
      for (float x = t.minX + 150; x < t.maxX - 150; x += 40)
        for (float z = t.minZ + 150; z < t.maxZ - 150; z += 40) {
          if (t.roadDistAt(x, z) < 80) continue;
          rough += std::fabs(t.heightAt(x + 19, z + 44) - t.heightAt(x, z)), n++;
        }
      CHECK(n > 50 && rough / float(n) > 2.5f, "dunes away from the road: %.1f m", rough / float(n));
      // Pine woods with heath and scrub between, as in the photos; none of the desert's things.
      // (--trees new: corsican_ and dunescots_ in their place, tools/plants/build_dunes_trees.py.)
      const int blackPines = count(s, "blackpine_") + count(s, "corsican_"), scotsPines = count(s, "scotspine_") + count(s, "dunescots_");
      CHECK(blackPines > 60, "black pine plantations: %d", blackPines);
      CHECK(scotsPines > 15, "Scots pines: %d", scotsPines);
      CHECK(count(s, "crowberry_") + count(s, "heather_") > 60, "crowberry and heather: %d", count(s, "crowberry_") + count(s, "heather_"));
      CHECK(count(s, "well") + count(s, "camel_") + count(s, "datepalm_") + count(s, "sandrock_") + count(s, "kasbah") + count(s, "tent") == 0,
            "no desert in the Netherlands");
      CHECK(count(s, "cottage") == 0, "no houses in the reserve");
      roots += count(s, "rootplate_"), snags += count(s, "deadpine_"), buckthorn += count(s, "seabuckthorn_");
      if (bike == Bike::Mtb) CHECK(count(s, "trailpost_") > 3 && count(s, "trailhead") == 1, "a waymarked trail through the dunes");
      else CHECK(count(s, "trailpost_") == 0, "no waymarks on the road");
    }
  CHECK(roots >= 4, "roots laid bare round the blowouts: %d on four stages", roots);
  CHECK(snags >= 8, "dead pines standing: %d on four stages", snags);
  CHECK(buckthorn >= 20, "sea buckthorn: %d on four stages", buckthorn);
}

void testRainforest() {
  const Biome& b = biome(BiomeId::Rainforest);
  CHECK(b.falls && b.forest > 1.1f && b.light.haze > 1.5f, "thick, misty forest with waterfalls");
  int falls = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(BiomeId::Rainforest, bike, seed, bike == Bike::Road ? Mode::Climb : Mode::Rolling);
      const Terrain& t = *st->terrain;
      const Scenery& s = st->scenery;
      // Forest all the way: far more trees than a stage in the Alps has, ferns under them, giants above.
      int trees = count(s, "jungle_") + count(s, "kapok_") + count(s, "gavilan_") + count(s, "virola_") + count(s, "ceiba_") + count(s, "almendro_");
      CHECK(trees > 3000, "%d trees in the rainforest", trees);
      CHECK(count(s, "kapok_") + count(s, "ceiba_") > 10 && count(s, "junglefern_") > 150 && count(s, "mossrock_") > 10, "kapoks, ferns and mossy rocks");
      CHECK(count(s, "pine") + count(s, "oak") + count(s, "chalet") == 0, "nothing from the Alps");
      // Each waterfall comes a good way down to a foot clear of the road, into a pool (the land's water).
      for (auto& f : s.falls) {
        CHECK(f.top.y - f.foot.y > 8, "a waterfall drops %.1f m", f.top.y - f.foot.y);
        CHECK(t.roadDistAt(f.foot.x, f.foot.z) > st->road.width / 2 + 2, "its pool is %.1f m from the road's centre", t.roadDistAt(f.foot.x, f.foot.z));
      }
      CHECK(t.waterVertexCount() >= t.waterSheetVertexCount() + 60 * s.falls.size(), "a pool at the foot of each (%zu water vertices)", t.waterVertexCount());
      falls += int(s.falls.size());
    }
  CHECK(falls >= 4, "%d waterfalls over four stages", falls);
  // Other biomes have none.
  auto alps = stageIn(BiomeId::Alpine, Bike::Road, 5, Mode::Climb);
  CHECK(alps->scenery.falls.empty() && count(alps->scenery, "mist") == 0, "no waterfalls in the Alps");
}

void testSavanna() {
  int herds = 0, animals = 0, mounds = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(BiomeId::Savanna, bike, seed);
      auto alps = stageIn(BiomeId::Alpine, bike, seed);
      const Terrain& t = *st->terrain;
      const Scenery& s = st->scenery;
      // A plain: the land off the road stands far less above and below it than in the Alps.
      auto rough = [](const Stage& g) {
        float sum = 0;
        int n = 0;
        for (float d = 100; d < g.course.length - 100; d += 40) {
          RoadPoint rp = g.road.at(d);
          for (float off : {-90.0f, 90.0f}) {
            Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, off));
            if (!g.terrain->inside(q.x, q.z, 5)) continue;
            sum += std::fabs(g.terrain->heightAt(q.x, q.z) - rp.pos.y), n++;
          }
        }
        return n ? sum / float(n) : 0.0f;
      };
      float flat = rough(*st), steep = rough(*alps);
      CHECK(flat < 0.75f * steep, "the plain is %.1f m off the road's height at 90 m out, the Alps %.1f", flat, steep);
      // Open country: acacias dotted about, not a forest; tall grass everywhere.
      int trees = count(s, "acacia_") + count(s, "tortilis_");
      CHECK(trees > 40 && trees < count(alps->scenery, "spruce_") + count(alps->scenery, "larch_"), "%d acacias", trees);
      CHECK(count(s, "redoat_") > 300, "%d tussocks of red oat grass", count(s, "redoat_"));
      // Bushed grassland (Kenya): thorn bushes and whistling thorns between the umbrella thorns.
      int bush = count(s, "thornbush_") + count(s, "whistling_");
      CHECK(bush > trees / 2, "%d thorn bushes and whistling thorns, %d acacias", bush, trees);
      std::printf("savanna %s seed %u: %d acacias, %d bushes, %d fever trees, %d euphorbias, %d tussocks, %d mounds, %d sansevieria\n",
                  bike == Bike::Mtb ? "mtb" : "road", seed, trees, bush, count(s, "fevertree_") + count(s, "yfever_"), count(s, "euphorbia_"),
                  count(s, "redoat_"), count(s, "termite"), count(s, "sansevieria_"));
      CHECK(count(s, "pine") + count(s, "chalet") + count(s, "cow") == 0, "nothing from the Alps");
      // The herds keep their distance.
      for (auto& h : s.herds) CHECK(t.roadDistAt(h.x, h.z) > 30, "a herd %.0f m from the road", t.roadDistAt(h.x, h.z));
      herds += int(s.herds.size());
      animals += count(s, "zebra") + count(s, "gazelle") + count(s, "giraffe") + count(s, "elephant");
      mounds += count(s, "termite");
    }
  CHECK(herds >= 8 && animals >= 5 * herds / 2, "%d animals in %d herds over four stages", animals, herds);
  CHECK(mounds >= 8, "%d termite mounds", mounds);
  auto alps = stageIn(BiomeId::Alpine, Bike::Road, 5);
  CHECK(count(alps->scenery, "zebra") + count(alps->scenery, "gazelle") == 0, "no zebra in the Alps");
  // The Alps' cows graze together in their pastures, off the road and on the level.
  const Terrain& at = *alps->terrain;
  int cows = 0, herded = 0;
  for (const Vector3& in : alps->scenery.stock) {
    cows++;
    float best = 1e9f;
    for (auto& h : alps->scenery.herds) best = std::min(best, std::hypot(in.x - h.x, in.z - h.z));
    herded += best < 30;
    CHECK(at.roadDistAt(in.x, in.z) > 6, "a cow %.1f m from the road", at.roadDistAt(in.x, in.z));
    CHECK(at.normalAt(in.x, in.z).y > 0.85f, "a cow on a slope of %.2f", at.normalAt(in.x, in.z).y);
  }
  CHECK(cows >= 8 && herded == cows, "%d cows, %d of them in a herd", cows, herded);
}

// The Alps' trees at their real size (tools/plants/build_alpine_trees.py): Norway spruce the forest's tree,
// larch among it and out in the pastures, Swiss stone pine (arolla) only up towards the tree line; none of the
// old 6-8 m pine_ cones left (with --trees new, the default).
void testAlpineTrees() {
  int spruce = 0, larch = 0, arolla = 0, old = 0, broad = 0, oldBroad = 0;
  for (unsigned seed : {5u, 11u})
    for (Bike bike : {Bike::Road, Bike::Mtb}) {
      auto st = stageIn(BiomeId::Alpine, bike, seed, Mode::Climb);
      const Scenery& s = st->scenery;
      spruce += count(s, "spruce_"), larch += count(s, "larch_"), arolla += count(s, "arolla_"), old += count(s, "pine_");
      broad += count(s, "maple_") + count(s, "beech_") + count(s, "rowan_"), oldBroad += count(s, "tree_");
      std::printf("alps %s seed %u: %zu trees instanced near the way\n", bike == Bike::Mtb ? "mtb" : "road", seed, s.treeLayer.spots.size());
    }
  CHECK(spruce > 200 && larch > 40 && spruce > 2 * larch, "%d spruces, %d larches", spruce, larch);
  CHECK(arolla > 0 && arolla < spruce, "%d arollas", arolla);
  CHECK(old == 0, "%d old pine_ cones left", old);
  CHECK(broad > 50 && oldBroad == 0, "%d sycamores, beeches and rowans in the valleys, %d of the old tree_", broad, oldBroad);
  std::printf("alps: %d spruce, %d larch, %d arolla\n", spruce, larch, arolla);
}

// Lapland's trees at their real size under snow (tools/plants/build_lapland_trees.py): spruce, Scots pine and
// mountain birch in place of lapspruce_, lappine_ and fellbirch_ (tykky_ and kelo_ stay).
void testLaplandTrees() {
  int spruce = 0, pine = 0, birch = 0, old = 0;
  for (unsigned seed : {5u, 11u}) {
    auto st = stageIn(BiomeId::Winter, Bike::Mtb, seed);
    const Scenery& s = st->scenery;
    spruce += count(s, "snowspruce_"), pine += count(s, "snowscots_"), birch += count(s, "mtnbirch_");
    old += count(s, "lapspruce_") + count(s, "lappine_") + count(s, "fellbirch_");
    std::printf("lapland seed %u: %zu trees instanced near the way\n", seed, s.treeLayer.spots.size());
  }
  CHECK(spruce > 200 && pine > 50 && birch > 20, "%d spruces, %d pines, %d birches", spruce, pine, birch);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("lapland: %d spruce, %d pine, %d birch\n", spruce, pine, birch);
}

// The Schoorl dunes' pines at their real size (tools/plants/build_dunes_trees.py): Corsican black pine and
// Scots pine in place of blackpine_ and scotspine_ (deadpine_ stays), the slacks' birches as silver birch.
void testDunesTrees() {
  int black = 0, scots = 0, birch = 0, old = 0;
  for (unsigned seed : {5u, 11u}) {
    auto st = stageIn(BiomeId::Dunes, Bike::Mtb, seed);
    const Scenery& s = st->scenery;
    black += count(s, "corsican_"), scots += count(s, "dunescots_"), birch += count(s, "silverbirch_");
    old += count(s, "blackpine_") + count(s, "scotspine_") + count(s, "birch_");
    std::printf("dunes seed %u: %zu trees instanced near the way\n", seed, s.treeLayer.spots.size());
  }
  CHECK(black > 200 && scots > 50, "%d black pines, %d Scots pines", black, scots);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("dunes: %d black pine, %d Scots pine, %d birch\n", black, scots, birch);
}

// The cherry valley's trees at their real size (tools/plants/build_sakura_trees.py): Somei-yoshino cherries in
// place of sakura_ (the avenues' too) and sugi in place of cedar_.
void testSakuraTrees() {
  int cherry = 0, sugi = 0, giant = 0, old = 0;
  for (unsigned seed : {5u, 11u}) {
    auto st = stageIn(BiomeId::Sakura, Bike::Mtb, seed);
    const Scenery& s = st->scenery;
    cherry += count(s, "yoshino_"), sugi += count(s, "sugi_"), giant += count(s, "sugi_2");
    old += count(s, "sakura_") + count(s, "cedar_");
    std::printf("sakura seed %u: %zu trees instanced near the way\n", seed, s.treeLayer.spots.size());
  }
  CHECK(cherry > 100 && sugi > 200, "%d cherries, %d sugi", cherry, sugi);
  CHECK(giant > 0 && giant * 8 < sugi, "%d giant sugi", giant);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("sakura: %d cherry, %d sugi (%d giants)\n", cherry, sugi, giant);
}

// Tuscany's and Provence's trees at their real size (tools/plants/build_med_trees.py): olive, Italian cypress and
// stone pine in place of olive_, cypress_ and stonepine_ (in the groves, avenues, crest clumps and farm drives too).
void testMedTrees() {
  int olive = 0, cypress = 0, pine = 0, old = 0;
  size_t inst = 0;
  for (BiomeId b : {BiomeId::Tuscany, BiomeId::Provence})
    for (unsigned seed : {5u, 11u}) {
      auto st = stageIn(b, Bike::Mtb, seed);
      const Scenery& s = st->scenery;
      olive += count(s, "olivetree_"), cypress += count(s, "ccypress_"), pine += count(s, "umbrella_");
      old += count(s, "olive_") + count(s, "cypress_") + count(s, "stonepine_");
      inst = std::max(inst, s.treeLayer.spots.size());
    }
  CHECK(olive > 500 && cypress > 50 && pine > 20, "%d olives, %d cypresses, %d stone pines", olive, cypress, pine);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("med: %d olive, %d cypress, %d stone pine; up to %zu trees instanced near the way\n", olive, cypress, pine, inst);
}

// The Savanna's trees at their real size (tools/plants/build_savanna_trees.py): umbrella thorn and fever tree in
// place of acacia_ and fevertree_0.
void testSavannaTrees() {
  int thorn = 0, fever = 0, old = 0;
  size_t inst = 0;
  for (unsigned seed : {5u, 7u, 11u}) {
    auto st = stageIn(BiomeId::Savanna, Bike::Mtb, seed);
    const Scenery& s = st->scenery;
    thorn += count(s, "tortilis_"), fever += count(s, "yfever_");
    old += count(s, "acacia_") + count(s, "fevertree_");
    inst = std::max(inst, s.treeLayer.spots.size());
  }
  CHECK(thorn > 100 && fever > 0, "%d umbrella thorns, %d fever trees", thorn, fever);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("savanna trees: %d umbrella thorn, %d fever; up to %zu trees instanced near the way\n", thorn, fever, inst);
}

// The Red rock canyon's trees at their real size (tools/plants/build_canyon_trees.py): Utah juniper and two-needle
// pinyon in place of juniper_ and pinyon_.
void testCanyonTrees() {
  int juniper = 0, pinyon = 0, old = 0;
  size_t inst = 0;
  for (unsigned seed : {5u, 7u}) {
    auto st = stageIn(BiomeId::Canyon, Bike::Mtb, seed);
    const Scenery& s = st->scenery;
    juniper += count(s, "osteo_"), pinyon += count(s, "edulis_");
    old += count(s, "juniper_") + count(s, "pinyon_");
    inst = std::max(inst, s.treeLayer.spots.size());
  }
  CHECK(juniper > 100 && pinyon > 20, "%d junipers, %d pinyons", juniper, pinyon);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("canyon trees: %d juniper, %d pinyon; up to %zu trees instanced near the way\n", juniper, pinyon, inst);
}

// The Coast's, the Coast path's and the Moor's hawthorns at their real size (tools/plants/build_hawthorn_trees.py),
// in place of hawthorn_; the Coast's combe trees as beech and maple.
void testBritishThorns() {
  int thorn = 0, bent = 0, combe = 0, old = 0;
  for (BiomeId b : {BiomeId::Coast, BiomeId::CoastPath, BiomeId::Moor})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(b, Bike::Mtb, seed);
      const Scenery& s = st->scenery;
      thorn += count(s, "thorn_"), bent += count(s, "thorn_0"), old += count(s, "hawthorn_");
      if (b == BiomeId::Coast) combe += count(s, "beech_") + count(s, "maple_"), old += count(s, "tree_");
    }
  CHECK(thorn > 50 && bent > 5, "%d hawthorns (%d wind-bent)", thorn, bent);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("british trees: %d hawthorns (%d wind-bent), %d combe beech/maple\n", thorn, bent, combe);
}

void testFjord() {
  // The far shore: water first, then a wall of mountains.
  float nearWall = 0, farLow = 1e9f, farHigh = 0;
  for (float a = 0; a < 6.28f; a += 0.05f) {
    float x = 3000 * std::cos(a), z = 3000 * std::sin(a);
    nearWall = std::max(nearWall, fjordWall(x, z, 200, 9));
    float w = fjordWall(x, z, 1600, 9);
    farLow = std::min(farLow, w), farHigh = std::max(farHigh, w);
  }
  CHECK(nearWall == 0, "open water 200 m out");
  CHECK(farLow > 250 && farHigh > 550 && farHigh < 1300, "the far shore stands %.0f to %.0f m high", farLow, farHigh);

  const Biome& b = biome(BiomeId::Fjord);
  CHECK(b.sea && b.fjord && b.falls, "sea, a far shore and waterfalls");
  CHECK(b.waterTop.r + b.waterTop.g + b.waterTop.b < 200, "dark water");
  int falls = 0, sheds = 0, racks = 0, houses = 0, birches = 0, pines = 0, rowans = 0, old = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(BiomeId::Fjord, bike, seed);
      const Terrain& t = *st->terrain;
      const Scenery& s = st->scenery;
      // Beyond the block: water close in, land standing high over it further out.
      int close = 0, closeWet = 0, far = 0, farTall = 0;
      for (const Soup* sp : t.skirtSoup().soups())
        for (Vector3 p : sp->pos) {
          float out = std::max({t.minX - p.x, p.x - t.maxX, t.minZ - p.z, p.z - t.maxZ});
          if (out > 110 && out < 200) close++, closeWet += p.y < t.waterY;
          if (out > 1300 && out < 2600) far++, farTall += p.y > t.waterY + 200;
        }
      CHECK(close > 0 && closeWet > close * 0.5f, "water round the block (%d of %d)", closeWet, close);
      CHECK(far > 0 && farTall > far * 0.8f, "mountains across it (%d of %d)", farTall, far);
      // Every boathouse stands at the water's edge.
      CHECK(count(s, "palm") + count(s, "beachhut") + count(s, "parasol") == 0, "nothing from the coast");
      falls += int(s.falls.size()), sheds += count(s, "naust"), racks += count(s, "fishrack"), houses += count(s, "fjordhouse_");
      // The trees at their real size (tools/plants/build_fjord_trees.py): downy birch, Scots pine, rowan.
      birches += count(s, "downybirch_"), pines += count(s, "nordpine_"), rowans += count(s, "rowan_");
      old += count(s, "birch_") + count(s, "pine_") + count(s, "tree_");
    }
  CHECK(birches > 200 && pines > 100 && rowans > 20, "%d birches, %d pines, %d rowans", birches, pines, rowans);
  CHECK(old == 0, "%d old trees left", old);
  std::printf("fjord: %d downy birches, %d Scots pines, %d rowans\n", birches, pines, rowans);
  CHECK(houses >= 8, "%d wooden houses", houses);
  CHECK(sheds >= 4 && racks >= 4, "%d boathouses, %d fish racks", sheds, racks);
  CHECK(falls >= 3, "%d waterfalls over four stages", falls);
}

void testProvence() {
  // The patchwork: with lavender, most of the land is fields and about
  // half the fields lavender; without (Tuscany), lavender is a rarity.
  int n = 0, purple = 0, crops = 0, tuscan = 0;
  for (float x = -3000; x < 3000; x += 37)
    for (float z = -3000; z < 3000; z += 41) {
      int f = fieldAt(x, z, 5, true);
      n++, crops += f >= 0, purple += f == 4, tuscan += fieldAt(x, z, 5, false) == 4;
    }
  CHECK(crops > n * 0.7f && purple > crops * 0.4f && purple < crops * 0.6f, "%d of %d fields lavender, of %d", purple, crops, n);
  CHECK(tuscan < n * 0.05f, "%d of %d lavender in Tuscany", tuscan, n);

  const Biome& b = biome(BiomeId::Provence);
  CHECK(b.fields && b.lavender, "fields of lavender");
  int houses = 0, hives = 0, mills = 0, huts = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(BiomeId::Provence, bike, seed);
      const Scenery& s = st->scenery;
      // Rows of lavender and of vines beside the road, pines and olives, poppies in the verge.
      CHECK(count(s, "lavender") > 400, "%d rows of lavender", count(s, "lavender"));
      CHECK(count(s, "vines") > 60, "%d rows of vines", count(s, "vines"));
      // (--trees new: umbrella_ and olivetree_ in their place, tools/plants/build_med_trees.py.)
      const int pines = count(s, "stonepine_") + count(s, "umbrella_"), olives = count(s, "olive_") + count(s, "olivetree_");
      CHECK(pines > 20 && olives > 20, "%d pines, %d olives", pines, olives);
      CHECK(count(s, "poppy_") > 100, "%d poppies", count(s, "poppy_"));
      CHECK(count(s, "farmhouse") + count(s, "cypress_") + count(s, "ccypress_") == 0, "nothing from Tuscany");
      houses += count(s, "mas_"), hives += count(s, "hives"), mills += count(s, "moulin"), huts += count(s, "borie");
    }
  // A row of lavender lies on the slope it's planted on: laid level, its
  // ends would hang in the air or go under the ground.
  {
    auto st = stageIn(BiomeId::Provence, Bike::Road, 5);
    const Terrain& t = *st->terrain;
    const Vector3 dir{0.8f, 0, 0.6f};
    float laid = 0, level = 0, worst = 0;
    int n = 0;
    for (float x = t.minX + 40; x < t.maxX - 40; x += 23)
      for (float z = t.minZ + 40; z < t.maxZ - 40; z += 23) {
        float ny = t.normalAt(x, z).y;
        if (ny < 0.9f || ny > 0.99f) continue;  // where rows go, and the land slopes
        if (t.onChannel(x, z)) continue;  // (not down a stream's banks)
        float y = t.heightAt(x, z);
        Matrix m = layAlong(t, {x, y, z}, dir, 3.2f, 0.5f);
        for (float end : {-3.2f, 3.2f}) {
          Vector3 e = Vector3Transform({end, 0, 0}, m);
          float gap = std::fabs(e.y - t.heightAt(e.x, e.z));
          laid += gap, worst = std::max(worst, gap);
          level += std::fabs(y - t.heightAt(x + dir.x * end, z + dir.z * end));
          n++;
        }
        // Still a row: as long as it was, and upright.
        Vector3 along = Vector3Subtract(Vector3Transform({1, 0, 0}, m), Vector3Transform({0, 0, 0}, m));
        Vector3 up = Vector3Subtract(Vector3Transform({0, 1, 0}, m), Vector3Transform({0, 0, 0}, m));
        CHECK(std::fabs(Vector3Length(along) - 1) < 1e-3f && std::fabs(Vector3Length(up) - 1) < 1e-3f && up.y > 0.75f,
              "a row at %.0f, %.0f is stretched or tipped over", x, z);
      }
    CHECK(n > 100, "only %d row ends on sloping ground", n);
    CHECK(laid / n < 0.12f && laid < level * 0.4f, "row ends %.2f m off the ground on average (%.2f m laid level)", laid / n, level / n);
    CHECK(worst < 0.8f, "a row end %.2f m off the ground", worst);
  }
  CHECK(houses >= 6, "%d farmhouses", houses);
  CHECK(hives >= 8 && huts >= 4 && mills >= 2, "%d rows of hives, %d stone huts, %d windmills", hives, huts, mills);
}

void testSakura() {
  const Biome& b = biome(BiomeId::Sakura);
  CHECK(b.petals, "fallen blossom on the grass");
  int temples = 0, pagodas = 0, houses = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(BiomeId::Sakura, bike, seed);
      const Scenery& s = st->scenery;
      // Blossom below, cedars above, bamboo in groves, azaleas in the verge.
      // (--trees new: yoshino_ and sugi_ in their place, tools/plants/build_sakura_trees.py.)
      const int cherries = count(s, "sakura_") + count(s, "yoshino_"), cedars = count(s, "cedar_") + count(s, "sugi_");
      CHECK(cherries > 300 && cedars > 100, "%d cherries, %d cedars", cherries, cedars);
      CHECK(count(s, "bamboo_") > 60, "%d bamboos", count(s, "bamboo_"));
      CHECK(count(s, "azalea_") > 100, "%d azaleas", count(s, "azalea_"));
      // Gates over the way: one or two great ones on a road, runs of them on a trail.
      int gates = count(s, "torii") - count(s, "temple");  // (each temple has its own)
      if (bike == Bike::Mtb) CHECK(gates >= 4, "%d gates over the trail", gates);
      else CHECK(gates >= 1, "%d gates over the road", gates);
      // No cherry's low crown fills the gates over a trail (those on the way itself; a temple's own is off it).
      if (bike == Bike::Mtb) {
        int filled = 0, over = 0;
        for (const Scenery::House& g : s.things) {
          if (g.name.rfind("torii", 0) != 0 || st->terrain->roadDistAt(g.p.x, g.p.z) > 2) continue;
          over++;
          bool in = false;
          for (const Scenery::House& q : s.things) in = in || (q.name.rfind("yoshino_", 0) == 0 && std::hypot(q.p.x - g.p.x, q.p.z - g.p.z) < 7.5f);
          // (Nor does a cedar stand between its pillars, or on their stones.)
          for (const Scenery::House& q : s.things) in = in || (q.name.rfind("sugi_", 0) == 0 && std::hypot(q.p.x - g.p.x, q.p.z - g.p.z) < 2.6f);
          filled += in;
        }
        CHECK(over >= 4 && filled == 0, "%d of the trail's %d gates have a cherry or a cedar growing into them", filled, over);
      }
      CHECK(count(s, "lantern") >= 8, "%d stone lanterns", count(s, "lantern"));
      CHECK(count(s, "pine_") + count(s, "cottage") == 0, "nothing from the Alps");
      // The temples stand back from the road on level ground, turned to face it.
      for (const Scenery::Shrine& sh : s.shrines) {
        float rd = st->terrain->roadDistAt(sh.pos.x, sh.pos.z);
        CHECK(rd > 18 && rd < 160, "a %s %.0f m from the road", sh.pagoda ? "pagoda" : "temple", rd);
        float nearer = st->terrain->roadDistAt(sh.pos.x + 10 * sh.toRoad.x, sh.pos.z + 10 * sh.toRoad.z);
        if (!sh.pagoda) CHECK(nearer < rd, "a temple faces the road (%.0f m, then %.0f m)", rd, nearer);
      }
      temples += count(s, "temple"), pagodas += count(s, "pagoda"), houses += count(s, "minka_");
    }
  CHECK(temples >= 4 && pagodas >= 3, "%d temples, %d pagodas over four stages", temples, pagodas);
  CHECK(houses >= 6, "%d farmhouses", houses);
}

void testVillageJunctions() {
  // A trail village's lane goes somewhere: past each end it leaves the
  // trail at an angle (a junction, not the trail turning into it) and
  // most of the time carries on off the map, or for its full 600 m (a
  // winding trail's land reaches further out than that, far out of sight).
  int spurs = 0, offMap = 0, villages = 0;
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Winter, BiomeId::Alpine, BiomeId::Moor, BiomeId::Tuscany})
    for (unsigned seed = 1; seed <= 6; seed++) {
      auto st = stageIn(b, Bike::Mtb, seed);
      const Terrain& t = *st->terrain;
      for (const Stretch& v : t.form.stretches) {
        if (v.kind != Setting::Village) continue;
        villages++;
        float l0, l1;
        villageLane(v, &l0, &l1);
        auto lines = villageSpurs(v, st->road, t);
        CHECK(lines.size() == 2, "two spurs");
        for (int end = 0; end < 2 && end < int(lines.size()); end++) {
          const auto& line = lines[size_t(end)];
          if (line.size() < 2) continue;
          spurs++;
          offMap += !t.inside(line.back().x, line.back().z, 2) || line.size() * 3 >= 590;
          // 40 m out it's well away from the trail: the two have parted.
          if (line.size() > 14) CHECK(t.roadDistAt(line[13].x, line[13].z) > 8, "spur off the trail: %.1f m", t.roadDistAt(line[13].x, line[13].z));
        }
      }
    }
  std::printf("village junctions: %d villages, %d spurs, %d go on out of sight\n", villages, spurs, offMap);
  CHECK(villages >= 5, "%d trail villages", villages);
  CHECK(spurs >= villages * 2 * 9 / 10, "%d spurs for %d villages", spurs, villages);
  CHECK(offMap >= spurs * 6 / 10, "%d of %d spurs go on out of sight", offMap, spurs);
}

void testSeaside() {
  // A seaside village is houses people live in; the beach huts stand in
  // rows on the beach.
  int huts = 0, houses = 0, rows = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed = 1; seed <= 4; seed++) {
      auto st = stageIn(BiomeId::Coast, bike, seed);
      const Scenery& s = st->scenery;
      int h = count(s, "beachhut_");
      huts += h, rows += h > 0;
      houses += count(s, "cottage") + count(s, "croft");
      // A British seaside (Andy's choice): no palms, no beach parasols.
      CHECK(count(s, "palm") + count(s, "parasol") == 0, "%d palms/parasols on a British seaside", count(s, "palm") + count(s, "parasol"));
    }
  std::printf("seaside: %d beach huts on %d stages, %d houses\n", huts, rows, houses);
  CHECK(rows >= 4 && huts >= 4 * rows, "%d beach huts on %d stages", huts, rows);
  CHECK(houses >= 10, "%d cottages", houses);
}

void testFarms() {
  // Tuscany's hilltop farms each have a white gravel drive that goes
  // somewhere: to the road, or on a trail away from it off the map,
  // never across the trail.
  int farms = 0, toRoad = 0, offMap = 0, crossing = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed = 1; seed <= 4; seed++) {
      auto st = stageIn(BiomeId::Tuscany, bike, seed);
      const Terrain& t = *st->terrain;
      const float hw = st->road.width / 2;
      for (const auto& f : st->scenery.farms) {
        farms++;
        const Vector3 e = f.drive.back();
        if (bike == Bike::Road) toRoad += t.roadDistAt(e.x, e.z) < hw + 6;
        else {
          offMap += !t.inside(e.x + (e.x - f.drive[f.drive.size() - 2].x) * 2, e.z + (e.z - f.drive[f.drive.size() - 2].z) * 2, 1);
          for (const Vector3& v : f.drive) crossing += t.roadDistAt(v.x, v.z) < hw + 4;
        }
      }
    }
  std::printf("farms: %d, %d drives reach the road, %d run off the map, %d points on the trail\n", farms, toRoad, offMap, crossing);
  CHECK(farms >= 12, "%d farms on 8 Tuscan stages", farms);
  CHECK(toRoad + offMap == farms, "%d of %d drives go somewhere", toRoad + offMap, farms);
  CHECK(crossing == 0, "%d drive points on the trail", crossing);
}

void testDaylight() {
  // Every biome a ride goes to is lit by day (Neon city, the night one, is retired).
  for (int k = 0; k < kRideBiomes; k++) CHECK(biome(BiomeId(k)).light.glow == 0, "%s: daylight", biome(BiomeId(k)).key);
}

void testVolcano() {
  // The cone: nothing outside its foot, rising all the way to the rim,
  // a crater inside it; bare lava high up, molten in the crater.
  Cone c;
  c.x = 100, c.z = -50, c.r = 400, c.h = 200, c.seed = 3;
  CHECK(c.height(100 + 401, -50) == 0 && c.height(100, -50 + 399) > 0, "the cone ends at its foot");
  float rim = 0, prev = 0;
  bool rising = true;
  for (float d = 400; d >= 400 * (1 - Cone::kCrater); d -= 4) {
    float h = c.height(100 + d * 0.6f, -50 + d * 0.8f);
    rising &= h >= prev - 0.5f;
    prev = h, rim = std::max(rim, h);
  }
  CHECK(rising && rim > 150 && rim <= 200, "the flank climbs to a rim at %.0f m", rim);
  CHECK(c.height(100, -50) < rim - 40, "the crater is %.0f m deep", rim - c.height(100, -50));
  Color green{90, 170, 80, 255};
  Color low = c.colour(green, 100 + 380, -50, 0.5f), high = c.colour(green, 100 + 150, -50 + 60, 0.5f), pit = c.colour(green, 101, -50, 0.5f);
  CHECK(low.g > low.r + 40, "green at the foot");
  CHECK(high.g < 110 && high.r < 140, "bare lava up the cone (%d %d %d)", high.r, high.g, high.b);
  CHECK(pit.r > 230 && pit.g > 90 && pit.b < 120, "molten rock in the crater");

  // The Volcano stage is Rotorua (Andy, 2026-12-08): no island, no cone;
  // the Whakarewarewa Forest's redwoods, pines and bush, steaming ground.
  const Biome& B = biome(BiomeId::Volcano);
  CHECK(!B.sea && !B.volcano, "Rotorua: no island, no cone");
  int vents = 0, pools = 0, scrub = 0;
  for (Bike bike : {Bike::Road, Bike::Mtb})
    for (unsigned seed : {5u, 7u}) {
      auto st = stageIn(BiomeId::Volcano, bike, seed, bike == Bike::Road ? Mode::Climb : Mode::Rolling);
      const Terrain& t = *st->terrain;
      const Scenery& s = st->scenery;
      CHECK(t.volcano.r == 0 && t.farVolcano.r == 0, "no volcano");
      const int redwoods = count(s, "redwood_") + count(s, "sequoia_"), pines = count(s, "radpine_") + count(s, "radiata_"),
                bush = count(s, "kanuka_") + count(s, "kunzea_") + count(s, "ponga_") + count(s, "mamaku_") + count(s, "wheki_");
      CHECK(redwoods > 100 && pines > 100 && bush > 100, "redwoods %d, pines %d, bush %d", redwoods, pines, bush);
      CHECK(count(s, "palm_") + count(s, "treefern_") + count(s, "hibiscus_") + count(s, "stonehead") + count(s, "outrigger") == 0, "nothing of the tropical island");
      std::printf("rotorua %s seed %u: %d redwoods, %d pines, %d bush, %d crown ferns, %d vents, %d mud pools, %d geokanuka, %zu steam\n",
                  bike == Bike::Mtb ? "mtb" : "road", seed, redwoods, pines, bush, count(s, "crownfern_"), count(s, "vent"), count(s, "mudpot_"),
                  count(s, "geokanuka_"), s.steam.size());
      vents += count(s, "vent"), pools += count(s, "mudpot_"), scrub += count(s, "geokanuka_");
      CHECK(int(s.steam.size()) >= count(s, "vent") + count(s, "mudpot_"), "every vent and mud pool steams: %zu for %d", s.steam.size(),
            count(s, "vent") + count(s, "mudpot_"));
      for (const Scenery::Steam& sm : s.steam) CHECK(rotoruaGeo(sm.base.x, sm.base.z, st->course.seed) > 0.5f, "steam only off the hot ground");
      int hot = 0;
      for (Vector2 p : s.treeSpots) hot += rotoruaGeo(p.x, p.y, st->course.seed) > 0.2f;
      CHECK(hot == 0, "no trees on the steaming ground: %d", hot);
    }
  CHECK(vents + pools >= 8 && scrub >= 40, "geothermal ground: %d vents, %d mud pools, %d stunted kanuka on four stages", vents, pools, scrub);
}

void testCoastPath() {
  // The South West Coast Path: the sea along one side of the trail the
  // whole way, land on the other; the trail on the cliff top, never in the
  // water; real cliffs at the edge; sand in some coves.
  const Biome& b = biome(BiomeId::CoastPath);
  CHECK(b.sea && b.cliffs && b.heath, "a coastline, with heath on the cliff tops");
  int beaches = 0, stacks = 0, boats = 0, sheep = 0, bracken = 0, harbours = 0, gorse = 0, thrift = 0, hedges = 0, engines = 0;
  for (Bike bike : {Bike::Mtb, Bike::Road})
    for (unsigned seed : {3u, 9u}) {
      auto st = stageIn(BiomeId::CoastPath, bike, seed);
      const Terrain& t = *st->terrain;
      const Scenery& s = st->scenery;
      CHECK(t.coast.on, "a coastline laid out");
      int n = 0, oneSide = 0, wet = 0, cliff = 0;
      for (float a = 50; a < st->course.length - 50; a += 25) {
        RoadPoint rp = st->road.at(a);
        if (t.form.bridgeAt(a, 5)) continue;  // (a stream's bed under the deck)
        n++;
        wet += t.heightAt(rp.pos.x, rp.pos.z) < t.waterY + 0.5f;
        // Within 220 m out to each side: water on one side, not the other.
        int sea[2] = {0, 0};
        for (int k = 0; k < 2; k++)
          for (float d = 10; d <= 220; d += 10) {
            Vector3 q = Vector3Add(rp.pos, Vector3Scale(rp.right, (k ? 1.0f : -1.0f) * d));
            if (t.inside(q.x, q.z) && t.heightAt(q.x, q.z) < t.waterY - 0.5f) sea[k]++;
          }
        oneSide += (sea[0] > 0) != (sea[1] > 0);
        // Out at the edge: a drop of 8 m or more within 12 m of it.
        float at, q;
        t.coast.locate(rp.pos.x, rp.pos.z, &at, &q);
        float e = t.coast.value(t.coast.edge, at), top = t.coast.value(t.coast.top, at);
        int i = std::clamp(int(at), 0, int(t.coast.out.size()) - 1);
        Vector3 o = t.coast.out[size_t(i)], ax = t.coast.axis[size_t(i)];
        Vector3 brink = Vector3Add(ax, Vector3Scale(o, e - 1)), below = Vector3Add(ax, Vector3Scale(o, e + 12));
        if (top > 15 && t.inside(below.x, below.z)) cliff += t.heightAt(brink.x, brink.z) - t.heightAt(below.x, below.z) > 8;
      }
      std::printf("coastpath %s seed %u: sea on one side at %d of %d points, %d cliffs, %d wet\n", bike == Bike::Mtb ? "mtb" : "road", seed,
                  oneSide, n, cliff, wet);
      CHECK(wet == 0, "the trail is in the sea at %d points", wet);
      CHECK(oneSide > n * 0.8f, "the sea on one side only at %d of %d points", oneSide, n);
      CHECK(cliff > n / 8, "cliffs at the edge at %d of %d points", cliff, n);
      for (float v : t.coast.beach) beaches += v > 0.6f;
      stacks += int(t.coast.stacks.size());
      boats += count(s, "fishingboat_"), sheep += count(s, "sheep"), bracken += count(s, "fern_");
      CHECK(count(s, "boat_") == 0, "fishing boats, not sailing dinghies");
      gorse += count(s, "gorse_"), thrift += count(s, "thrift_"), hedges += count(s, "cornish_hedge"), engines += count(s, "enginehouse");
      CHECK(count(s, "palm_") == 0 && count(s, "beachhut") == 0 && count(s, "parasol") == 0, "Cornwall, not the Med");
      CHECK(count(s, "trailpost_") == 0, "a national trail's waymarks, not a trail centre's grade posts");
      // A village here is a fishing village down at a cove: its harbour's
      // cliff line further in than the headlands either side.
      const Coastline& cl = t.coast;
      for (size_t i = 0; i < cl.harbour.size(); i++) {
        if (cl.harbour[i] < 0.99f || (i > 0 && cl.harbour[i - 1] >= 0.99f)) continue;
        size_t j = i;
        while (j + 1 < cl.harbour.size() && cl.harbour[j + 1] >= 0.99f) j++;
        const size_t mid = (i + j) / 2, w = size_t(60 / cl.step);
        if (i < w || j + w >= cl.harbour.size()) continue;
        harbours++;
        const float in = cl.edge[mid] - cl.trail[mid];
        const float left = cl.edge[i - w] - cl.trail[i - w], right = cl.edge[j + w] - cl.trail[j + w];
        CHECK(left > in && right > in, "a cove: harbour %.0f m out, headlands %.0f and %.0f m", in, left, right);
        CHECK(cl.beach[mid] > 0.9f, "sand in front of the harbour");
      }
    }
  std::printf("coastpath: %d beach points, %d stacks, %d boats, %d sheep, %d bracken, %d harbours\n", beaches, stacks, boats, sheep, bracken, harbours);
  CHECK(harbours > 0, "a fishing village with its harbour somewhere");
  std::printf("coastpath: %d gorse, %d thrift, %d hedge lengths, %d engine houses\n", gorse, thrift, hedges, engines);
  CHECK(gorse > 400 && thrift > 800 && hedges > 50 && engines >= 2, "gorse %d, thrift %d, hedges %d, engine houses %d", gorse, thrift, hedges, engines);
  CHECK(beaches > 0, "sand in a cove somewhere");
  CHECK(boats > 0 && sheep > 10 && bracken > 300, "boats %d, sheep %d, bracken %d", boats, sheep, bracken);
}

}  // namespace

void testBridgesOverWater() {
  // Every bridge crosses water (Andy, 2026-12-17: a trail bridge over a dry
  // rocky bed; a third of them were): its stream under the deck, or the
  // lake itself. (Not the canyon's dry washes, nor a named route's own.)
  int bridges = 0, dry = 0;
  for (BiomeId b : {BiomeId::Moor, BiomeId::Autumn, BiomeId::Fjord, BiomeId::Coast})
    for (Bike bike : {Bike::Mtb, Bike::Road})
      for (unsigned seed : {1u, 2u}) {
        auto st = stageIn(b, bike, seed);
        const Terrain& t = *st->terrain;
        for (const Bridge& br : t.form.bridges) {
          if (br.planned) continue;
          bridges++;
          float best = FLT_MAX;
          for (const Terrain::Channel& ch : t.channels())
            for (const Vector3& p : ch.pts) best = std::min(best, std::hypot(p.x - br.centre.x, p.z - br.centre.z));
          const bool lake = t.heightAt(br.centre.x, br.centre.z) < t.waterY + 0.3f;
          if (best > 4 && !lake) {
            dry++;
            std::printf("dry bridge: %s %s seed %u at %.0f m\n", biome(b).key, bike == Bike::Mtb ? "mtb" : "road", seed, br.at);
          }
        }
      }
  std::printf("bridges over water: %d of %d\n", bridges - dry, bridges);
  CHECK(bridges >= 8 && dry == 0, "%d of %d bridges over a dry bed", dry, bridges);
}

// The shrubs are what grows in each stage's country (scenery.cpp shrubAt,
// tools/plants/build_shrubs.py), where one round bush stood in all of them;
// and the trail's posts are few, at the places that need one.
void testShrubs() {
  struct Want {
    BiomeId b;
    std::vector<const char*> grow;
  };
  static const char* all[] = {"bramble_", "hollybush_", "greywillow_", "greenalder_", "mugo_", "mastic_", "camellia_", "manuka_", "miconia_"};
  for (const Want& w : std::vector<Want>{{BiomeId::Autumn, {"bramble_", "hollybush_"}},
                                         {BiomeId::Spring, {"bramble_", "hollybush_"}},
                                         {BiomeId::Moor, {"greywillow_", "bramble_"}},
                                         {BiomeId::Coast, {"bramble_"}},
                                         {BiomeId::CoastPath, {"bramble_"}},
                                         {BiomeId::Fjord, {"greywillow_"}},
                                         {BiomeId::Alpine, {"greenalder_"}},
                                         {BiomeId::Tuscany, {"mastic_"}},
                                         {BiomeId::Provence, {"mastic_"}},
                                         {BiomeId::Sakura, {"camellia_"}},
                                         {BiomeId::Volcano, {"manuka_"}},
                                         {BiomeId::Rainforest, {"miconia_"}}}) {
    auto st = stageIn(w.b, Bike::Mtb, 5);
    const Scenery& s = st->scenery;
    CHECK(count(s, "bush_") == 0, "%s: %d round bushes", biomeKey(w.b), count(s, "bush_"));
    std::printf("shrubs %s:", biomeKey(w.b));
    for (const char* k : all) {
      const int n = count(s, k);
      if (n) std::printf(" %s %d", k, n);
      bool wanted = false;
      for (const char* g : w.grow) wanted |= std::strcmp(g, k) == 0;
      if (wanted) CHECK(n >= 20, "%s: %d %s", biomeKey(w.b), n, k);
      // (Willow by the water and dwarf pine up high, where a stage has them.)
      else if (std::strcmp(k, "greywillow_") && std::strcmp(k, "mugo_")) CHECK(n == 0, "%s: %d %s don't grow there", biomeKey(w.b), n, k);
    }
    const int posts = count(s, "trailpost_"), signs = count(s, "trailhead");
    std::printf("; %d posts, %d boards, %d lanterns, %d gates, %.0f m\n", posts, count(s, "boardwalk_"), count(s, "lantern"), count(s, "torii"), st->course.length);
    std::vector<Vector4> sections;  // the boards: x, z, their top, course distance
    // None of it stands on a berm or a jump's earth, or in one of the trail's obstacles.
    for (const Scenery::House& h : s.things) {
      const bool post = h.name.rfind("trailpost_", 0) == 0;
      if (!post && h.name.rfind("torii", 0) != 0 && h.name.rfind("lantern", 0) != 0 && h.name.rfind("boardwalk_", 0) != 0 && h.name != "trailhead") continue;
      const float e = st->terrain->earthAt(h.p.x, h.p.z), at = st->terrain->roadSAt(h.p.x, h.p.z);
      CHECK(e < (h.name.rfind("torii", 0) == 0 ? 0.13f : 0.05f), "%s: a %s on %.2f m of a berm or jump at %.0f m", biomeKey(w.b), h.name.c_str(), e, at);
      const Obstacle* ob = obstacleAt(st->course, at, 1);
      if (post || h.name.rfind("boardwalk_", 0) == 0) CHECK(!ob, "%s: a %s in an obstacle at %.0f m", biomeKey(w.b), h.name.c_str(), at);
      // (The boards lie on the trail, not half buried in its crown, and within a step of it.)
      if (h.name.rfind("boardwalk_", 0) == 0) {
        const float top = h.p.y + 0.063f, over = top - st->terrain->surfaceAt(h.p.x, h.p.z);
        CHECK(over > 0.03f && over < 0.36f, "%s: boards' tops %.2f m over the trail at %.0f m", biomeKey(w.b), over, at);
        float mid = at, d = 1e9f;  // (where exactly: roadSAt is a grid's guess)
        for (float b : s.boards)
          if (const Vector3 q = st->road.at(b).pos; std::hypot(q.x - h.p.x, q.z - h.p.z) < d) d = std::hypot(q.x - h.p.x, q.z - h.p.z), mid = b;
        const float wheels = st->road.at(mid).pos.y - top;
        CHECK(d < 0.1f && std::fabs(wheels) < 0.03f, "%s: the wheels run %.2f m over the boards at %.0f m", biomeKey(w.b), wheels, mid);
        sections.push_back({h.p.x, h.p.z, top, mid});
      }
    }
    // No mud or earth stands up through the boards (the trail's churned shoulders did, on the moor).
    int through = 0;
    float worst = 0, worstAt = 0;
    for (const Soup* sp : s.soup.soups())
      for (size_t i = 0; i < sp->pos.size() && !sections.empty(); i++) {
        if (isPlantMaterial(sp->mat[i])) continue;
        const Vector3 p = sp->pos[i];
        for (const Vector4& b : sections) {
          if (std::hypot(p.x - b.x, p.z - b.y) > 0.4f) continue;
          const RoadPoint r = st->road.at(b.w);
          const float along = (p.x - b.x) * r.forward.x + (p.z - b.y) * r.forward.z, slope = st->road.at(b.w + 0.5f).pos.y - st->road.at(b.w - 0.5f).pos.y;
          const float up = p.y - b.z - along * slope;
          if (up > 0.01f && up < 0.3f) through++;
          if (up < 0.3f && up > worst) worst = up, worstAt = b.w;
        }
      }
    CHECK(through == 0, "%s: %d corners of the trail stand through the boards, %.2f m at %.0f m", biomeKey(w.b), through, worst, worstAt);
    if (w.b != BiomeId::CoastPath) CHECK(posts >= 2 && signs == 1, "%s: %d posts, %d start signs", biomeKey(w.b), posts, signs);
  }
}

int main() {
  preloadParts();
  testEveryBiome();
  testBridgesOverWater();
  testDunes();
  testVolcano();
  testRainforest();
  testSavanna();
  testAlpineTrees();
  testLaplandTrees();
  testDunesTrees();
  testSakuraTrees();
  testMedTrees();
  testSavannaTrees();
  testCanyonTrees();
  testBritishThorns();
  testShrubs();
  testFjord();
  testProvence();
  testSakura();
  testCoastPath();
  testDaylight();
  testVillageJunctions();
  testSeaside();
  testFarms();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("biomes: all passed\n");
  return failures ? 1 : 0;
}

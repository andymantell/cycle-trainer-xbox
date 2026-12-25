// Incidental detail (detail.h): an instance lands where the soup's model
// would (place() and a rock's lean), every piece is packed into exactly one
// run of one block, and the English woods' floor lies on the land, off the
// trail's worn line and out of the water, the same every time.
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <random>

#include "biome.h"
#include "leaf_sprays.h"
#include "scene.h"
#include "stage.h"
#include "view.h"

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

std::unique_ptr<Stage> stageOf(BiomeId b, bool mtb, unsigned seed = 7) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(b) + 1;
  spec.bike = mtb ? 1 : 0;
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0);
}

// The instance as packed, read back.
DetailPiece unpack(const Soup& s, size_t i, int kind) {
  DetailPiece p;
  p.kind = kind;
  p.at = s.pos[i];
  p.yaw = s.nrm[i].x, p.scale = s.nrm[i].y, p.tilt = s.nrm[i].z;
  p.tiltAxis = {s.uv[i].x, 0, s.uv[i].y};
  p.tint = s.col[i].r / 255.0f * 2, p.rank = s.col[i].g / 255.0f, p.reach = s.col[i].b / 255.0f * kDetailMaxReach;
  return p;
}

// The most boulder triangles (scenery.cpp rocksToDetail: ~2,600 each close
// up, ~600 to 40 m) all round the riding camera, as drawDetail picks their
// levels, at any point along the way.
long boulderTris(const Stage& st) {
  const Detail& d = st.scenery.detail;
  auto tris = [&](const std::string& n) { return hasPart(n) ? long(part(n).pos.size() / 3) : -1L; };
  long worst = 0;
  for (float sAt = st.road.first() + 50; sAt < st.road.last() - 50; sAt += 50) {
    const Vector3 eye = st.road.at(sAt).pos;
    long sum = 0;
    for (const DetailChunk& ck : d.chunks)
      for (const DetailRange& r : ck.ranges) {
        const DetailKind& kd = d.kinds[size_t(r.kind)];
        if (kd.levelNear <= 0) continue;
        const long t0 = tris(kd.part), t1 = tris(kd.part + "_mid"), t2 = tris(kd.part + "_far");
        const Soup& s = d.blocks[size_t(r.block)].inst;
        for (int i = r.first; i < r.first + r.count; i++) {
          const DetailPiece p = unpack(s, size_t(i), r.kind);
          const float dd = std::hypot(p.at.x - eye.x, p.at.z - eye.z);
          if (dd > p.reach) continue;
          sum += dd < kd.levelNear ? t0 : dd < kd.levelLite ? t1 : t2;
        }
      }
    worst = std::max(worst, sum);
  }
  return worst;
}

void testPlacementMatchesTheSoup() {
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> u(0, 1);
  for (int n = 0; n < 200; n++) {
    DetailPiece p;
    p.at = {u(rng) * 200 - 100, u(rng) * 30, u(rng) * 200 - 100};
    p.yaw = u(rng) * 40, p.scale = 0.5f + u(rng) * 1.5f;
    Matrix m = MatrixMultiply(MatrixMultiply(MatrixScale(p.scale, p.scale, p.scale), MatrixRotateY(p.yaw)), MatrixTranslate(p.at.x, p.at.y, p.at.z));
    if (n % 2) {
      // A rock's lean, as settle() gives it.
      const float a = u(rng) * 6.283f;
      p.tiltAxis = {std::cos(a), 0, std::sin(a)}, p.tilt = u(rng) * 0.9f;
      m.m12 = m.m13 = m.m14 = 0;
      m = MatrixMultiply(m, MatrixRotate(p.tiltAxis, p.tilt));
      m.m12 = p.at.x, m.m13 = p.at.y, m.m14 = p.at.z;
    }
    const Vector3 local{u(rng) * 2 - 1, u(rng), u(rng) * 2 - 1};
    const Vector3 want = Vector3Transform(local, m), got = detailPoint(p, local);
    CHECK(Vector3Distance(want, got) < 1e-3f, "an instance lands as place() puts the model: off by %.4f m", Vector3Distance(want, got));
  }
}

void testPacking() {
  Detail d;
  const int a = d.kind("litter_0", false, false), b = d.kind("branch_0", false, true);
  CHECK(d.kind("litter_0", false, false) == a && a != b, "a kind is found again, not added twice");
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> u(0, 1);
  const int n = 150000;  // (more than two blocks' worth)
  for (int i = 0; i < n; i++) {
    DetailPiece p;
    p.kind = u(rng) < 0.5f ? a : b;
    p.at = {u(rng) * 800, 0, u(rng) * 800};
    p.reach = 20 + 40 * u(rng);
    d.add(p);
  }
  d.finish();
  CHECK(d.instances == n, "every piece counted: %ld", d.instances);
  CHECK(d.blocks.size() >= 3, "packed into blocks of at most %d: %zu", kDetailBlock, d.blocks.size());
  long packed = 0, ranged = 0;
  for (const DetailBlock& bl : d.blocks) {
    CHECK(bl.count <= kDetailBlock && bl.count == int(bl.inst.pos.size()), "a block holds what it counts");
    packed += bl.count;
  }
  for (const DetailChunk& ck : d.chunks) {
    float reach = 0;
    for (const DetailRange& r : ck.ranges) {
      ranged += r.count;
      reach = std::max(reach, r.reach);
      const Soup& s = d.blocks[size_t(r.block)].inst;
      CHECK(r.first >= 0 && r.first + r.count <= int(s.pos.size()), "a run lies inside its block");
      CHECK(r.sub[0] == 0 && r.sub[kDetailSubs * kDetailSubs] == r.count, "the small squares cover the run");
      for (int q = 0; q < kDetailSubs * kDetailSubs; q++) {
        CHECK(r.sub[q] <= r.sub[q + 1], "the small squares in order");
        const float x0 = float(ck.cx) * kDetailChunk + float(q % kDetailSubs) * kDetailSub, z0 = float(ck.cz) * kDetailChunk + float(q / kDetailSubs) * kDetailSub;
        for (int i = r.sub[q]; i < r.sub[q + 1]; i++) {
          const Vector3 p = s.pos[size_t(r.first + i)];
          CHECK(p.x >= x0 - 1e-3f && p.x <= x0 + kDetailSub + 1e-3f && p.z >= z0 - 1e-3f && p.z <= z0 + kDetailSub + 1e-3f,
                "a piece lies in its small square");
        }
      }
      for (int i = r.first; i < r.first + r.count; i++) {
        const Vector3 p = s.pos[size_t(i)];
        CHECK(p.x >= ck.box.min.x && p.x <= ck.box.max.x && p.z >= ck.box.min.z && p.z <= ck.box.max.z, "a square's box holds its pieces");
        CHECK(s.col[size_t(i)].b / 255.0f * kDetailMaxReach <= r.reach + 1.1f, "a run's reach covers its pieces'");
      }
    }
    CHECK(std::fabs(reach - ck.reach) < 1e-3f, "a square's reach is its furthest run's");
  }
  CHECK(packed == n && ranged == n, "every piece in exactly one run: %ld packed, %ld in runs", packed, ranged);
}

void testWoodsFloor() {
  long counts[2] = {0, 0};
  // (The Alpine stage's, the moor's, the fjord's and the coasts' floors too: scenery.cpp alpineFloor, moorFloor, fjordFloor, coastFloor.)
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Spring, BiomeId::Alpine, BiomeId::Moor, BiomeId::Fjord, BiomeId::Coast, BiomeId::CoastPath, BiomeId::Canyon, BiomeId::Tuscany, BiomeId::Provence, BiomeId::Sakura, BiomeId::Rainforest, BiomeId::Savanna, BiomeId::Winter, BiomeId::Volcano, BiomeId::Dunes})
    for (int mtb = 0; mtb < 2; mtb++) {
      auto st = stageOf(b, mtb);
      const Terrain& t = *st->terrain;
      const Detail& d = st->scenery.detail;
      std::printf("%s %s: %ld pieces of detail, %zu kinds, %zu squares, %zu blocks\n", biomeKey(b), mtb ? "mtb" : "road", d.instances, d.kinds.size(),
                  d.chunks.size(), d.blocks.size());
      CHECK(d.instances > 1500, "%s's floor has its leaves, branches and ferns: %ld", biomeKey(b), d.instances);
      CHECK(d.pieces.empty(), "the pieces are packed once built");
      long floating = 0, wet = 0, onLine = 0, pieces = 0;
      for (const DetailChunk& ck : d.chunks)
        for (const DetailRange& r : ck.ranges) {
          const std::string& name = d.kinds[size_t(r.kind)].part;
          const Soup& s = d.blocks[size_t(r.block)].inst;
          for (int i = r.first; i < r.first + r.count; i++) {
            const DetailPiece p = unpack(s, size_t(i), r.kind);
            pieces++;
            // (A dry-stone wall's stones stand on the wall, not the land:
            // walls_test checks them.)
            if (name.rfind("wallstone_", 0) == 0) continue;
            // (Settled as putModel settles: no foot more than the 2 cm
            // settle() leaves, plus the 8 mm a drift is lifted.)
            for (const Vector3& f : partBase(name)) {
              const Vector3 w = detailPoint(p, f);
              floating += w.y - t.surfaceAt(w.x, w.z) > 0.03f;
            }
            // (Plants only: a stone may lie anywhere it settles on the
            // ground, a lake's shingle, a waterfall's pool (putRockAsIs),
            // a shore it is bedded in, or the fjord's bed in the shallows
            // where a fall comes down; settled is what the floating check
            // above holds it to.)
            const bool stone = d.kinds[size_t(r.kind)].levelNear > 0;
            wet += !stone && p.at.y < t.waterY + 0.5f;
            // (A stone in the stream down under a bridge isn't on the way over it.)
            if (stone && st->road.at(t.roadSAt(p.at.x, p.at.z)).pos.y - p.at.y > 2) continue;
            // (But the roots that cross a trail: scenery.cpp putRoots.)
            if (mtb) onLine += t.roadDistAt(p.at.x, p.at.z) < kTrailLine / 2 && d.kinds[size_t(r.kind)].part.rfind("trailroots_", 0) != 0;
            else onLine += t.roadDistAt(p.at.x, p.at.z) < st->road.width / 2;
          }
        }
      CHECK(pieces == d.instances, "every piece is in a run");
      {
        // (How many of each, by model family.)
        std::map<std::string, long> byKind;
        for (const DetailChunk& ck : d.chunks)
          for (const DetailRange& r : ck.ranges) {
            const std::string& name = d.kinds[size_t(r.kind)].part;
            byKind[name.substr(0, name.find_last_of('_'))] += r.count;
          }
        std::printf("   pieces:");
        for (const auto& [k, n] : byKind) std::printf(" %s %ld", k.c_str(), n);
        std::printf("\n");
      }
      {
        // What the riding camera would draw (all round it, as if in view):
        // the most triangles at any point along the way, by level of detail.
        auto tris = [&](const std::string& n) { return hasPart(n) ? long(part(n).pos.size() / 3) : -1L; };
        long worst = 0, worstFull = 0;
        std::map<std::string, long> worstKinds;
        for (float sAt = st->road.first() + 50; sAt < st->road.last() - 50; sAt += 100) {
          const Vector3 eye = st->road.at(sAt).pos;
          long sum = 0, full = 0;
          std::map<std::string, long> byKind;
          for (const DetailChunk& ck : d.chunks)
            for (const DetailRange& r : ck.ranges) {
              const DetailKind& kd = d.kinds[size_t(r.kind)];
              const std::string& name = kd.part;
              const float nearAt = kd.levelNear > 0 ? kd.levelNear : kDetailNear, liteAt = kd.levelLite > 0 ? kd.levelLite : kDetailLite;
              const long t0 = tris(name), t1 = tris(name + "_mid") < 0 ? t0 : tris(name + "_mid");
              const long t2 = tris(name + "_far") < 0 ? t1 : tris(name + "_far");
              const Soup& s = d.blocks[size_t(r.block)].inst;
              for (int i = r.first; i < r.first + r.count; i++) {
                const DetailPiece p = unpack(s, size_t(i), r.kind);
                const float dd = std::hypot(p.at.x - eye.x, p.at.z - eye.z);
                if (dd > p.reach) continue;
                const long n = dd < nearAt ? t0 : dd < liteAt ? t1 : t2;
                sum += n, full += dd < nearAt ? n : 0;
                byKind[name.substr(0, name.find_last_of('_'))] += n;
              }
            }
          if (sum > worst) worst = sum, worstFull = full, worstKinds = byKind;
        }
        std::printf("  most detail triangles round the camera: %.0fk (%.0fk of them full models within %.0f m)\n", worst / 1000.0, worstFull / 1000.0, kDetailNear);
        std::vector<std::pair<long, std::string>> top;
        for (const auto& [k, n] : worstKinds) top.push_back({n, k});
        std::sort(top.rbegin(), top.rend());
        std::printf("   by kind:");
        for (size_t i = 0; i < top.size() && i < 8; i++) std::printf(" %s %.0fk", top[i].second.c_str(), top[i].first / 1000.0);
        std::printf("\n");
      }
      CHECK(floating == 0, "%s: nothing hangs over the land: %ld feet", biomeKey(b), floating);
      CHECK(wet == 0, "%s: nothing in the water: %ld", biomeKey(b), wet);
      CHECK(onLine == 0, "%s: nothing on the road or the worn line: %ld", biomeKey(b), onLine);
      if (!mtb && (b == BiomeId::Autumn || b == BiomeId::Spring)) counts[b == BiomeId::Spring] = d.instances;
    }
  // The same stage, built again, lays the same floor.
  auto again = stageOf(BiomeId::Autumn, false);
  CHECK(again->scenery.detail.instances == counts[0], "the same every time: %ld then %ld", counts[0], again->scenery.detail.instances);
  // Where the boulders are thickest: few enough triangles near the camera.
  for (BiomeId b : {BiomeId::Alpine, BiomeId::Moor, BiomeId::Fjord, BiomeId::Volcano, BiomeId::Autumn, BiomeId::Spring, BiomeId::Rainforest, BiomeId::Savanna})
    for (int mtb = 0; mtb < 2; mtb++) {
      auto st = stageOf(b, mtb);
      const long n = boulderTris(*st);
      long rocks = 0;
      for (const DetailChunk& ck : st->scenery.detail.chunks)
        for (const DetailRange& r : ck.ranges) rocks += st->scenery.detail.kinds[size_t(r.kind)].levelNear > 0 ? r.count : 0;
      std::printf("%s %s: %ld boulders drawn instanced, at most %.0fk of their triangles round the camera\n", biomeKey(b), mtb ? "mtb" : "road", rocks, n / 1000.0);
      // (Where a big one lies close beside the way: for pictures of them, --s.)
      std::string beside;
      int shown = 0;
      for (const DetailChunk& ck : st->scenery.detail.chunks)
        for (const DetailRange& r : ck.ranges) {
          const DetailKind& kd = st->scenery.detail.kinds[size_t(r.kind)];
          if (kd.levelNear <= 0 || shown >= 6) continue;
          const Soup& s = st->scenery.detail.blocks[size_t(r.block)].inst;
          for (int i = r.first; i < r.first + r.count && shown < 6; i++) {
            const DetailPiece p = unpack(s, size_t(i), r.kind);
            const float rd = st->terrain->roadDistAt(p.at.x, p.at.z);
            if (p.scale * partSize(kd.part) < 2.0f || rd > 7 || rd < 3) continue;
            char buf[48];
            std::snprintf(buf, sizeof buf, " s %.0f (%.1f m off)", st->terrain->roadSAt(p.at.x, p.at.z), rd);
            beside += buf, shown++;
          }
        }
      std::printf("  big boulders beside the way at:%s\n", beside.c_str());
      CHECK(n < 1000000, "%s: boulders round the camera: %ld triangles", biomeKey(b), n);
    }
}


// The trees' lower trunks in modelled bark (tools/plants/build_boles.py), whose wide roots reach the ground on any bank.
void testBoles(const Stage& st, const char* where) {
  const Terrain& t = *st.terrain;
  const Detail& d = st.scenery.treeLayer;
  long boles = 0, hung = 0;
  float most = 0;
  std::string worst;
  for (const DetailChunk& ck : d.chunks)
    for (const DetailRange& r : ck.ranges) {
      const DetailKind& k = d.kinds[size_t(r.kind)];
      if (!k.bole) continue;
      const Soup& bark = part(k.part);
      float foot = 1e9f;
      for (const Vector3& v : bark.pos) foot = std::min(foot, v.y);
      for (int i = r.first; i < r.first + r.count; i++) {
        const DetailPiece p = unpack(d.blocks[size_t(r.block)].inst, size_t(i), r.kind);
        float over = 0;
        for (const Vector3& v : bark.pos) {
          if (v.y > foot + 0.02f) continue;
          const Vector3 w = detailPoint(p, v);
          over = std::max(over, w.y - t.surfaceAt(w.x, w.z));
        }
        boles++, hung += over > 0.03f;
        if (over > most) most = over, worst = k.part;
      }
    }
  std::printf("%s: %ld trunks of modelled bark\n", where, boles);
  CHECK(boles > 100 && hung == 0, "%s: no trunk's roots hang over the land: %ld of %ld, by up to %.2f m (%s)", where, hung, boles, most, worst.c_str());
}

// The real-height trees drawn instanced near the road in the English woods
// (Scenery::treeLayer, --trees new; the Autumn woods' in October colour),
// and none of them with --trees old.
void testTreeLayer() {
  for (BiomeId b : {BiomeId::Volcano, BiomeId::Alpine, BiomeId::Sakura, BiomeId::Fjord, BiomeId::Dunes, BiomeId::Tuscany, BiomeId::Provence, BiomeId::Savanna, BiomeId::Canyon, BiomeId::Rainforest}) testBoles(*stageOf(b, true), biomeKey(b));
  for (BiomeId b : {BiomeId::Spring, BiomeId::Autumn})
  for (int mtb = 0; mtb < 2; mtb++) {
    const bool au = b == BiomeId::Autumn;
    auto st = stageOf(b, mtb);
    const Terrain& t = *st->terrain;
    const Detail& d = st->scenery.treeLayer;
    std::printf("%s %s: %ld instanced trees, %zu kinds, %zu squares\n", biomeKey(b), mtb ? "mtb" : "road", d.instances, d.kinds.size(), d.chunks.size());
    CHECK(d.instances > 100, "the woods' trees near the road are instanced: %ld", d.instances);
    long floating = 0, onLine = 0, notOak = 0, whole = 0, pieces = 0;
    std::set<std::string> species;
    for (const DetailChunk& ck : d.chunks)
      for (const DetailRange& r : ck.ranges) {
        const DetailKind& k = d.kinds[size_t(r.kind)];
        if (k.levelNear == kHouseNear) continue;  // (a village's houses share the layer: scenery.cpp gHouseLayer)
        if (k.bole) continue;  // (testBoles)
        const bool shrub = k.levelNear == kShrubNear;  // (nor the shrubs: they only have to stand right)
        if (k.levelNear == kPropNear) continue;
        bool known = shrub;
        for (const char* sp : {"oak", "beech", "maple", "hornbeam", "silverbirch"})
          if (k.part.rfind(std::string(sp) + (au ? "au_" : "_"), 0) == 0) known = true, species.insert(sp);
        notOak += !known;
        CHECK((shrub || (k.levelNear == kTreeNear && k.levelLite == kTreeLite)) && k.shadow && k.sway, "a tree's levels, shadow and sway");
        const Soup& s = d.blocks[size_t(r.block)].inst;
        for (int i = r.first; i < r.first + r.count; i++) {
          const DetailPiece p = unpack(s, size_t(i), r.kind);
          pieces++;
          whole += s.col[size_t(i)].a == 0;
          for (const Vector3& f : partBase(k.part)) {
            const Vector3 w = detailPoint(p, f);
            floating += w.y - t.surfaceAt(w.x, w.z) > 0.03f;
          }
          if (mtb) onLine += t.roadDistAt(p.at.x, p.at.z) < kTrailLine / 2 + 0.3f;
          else onLine += t.roadDistAt(p.at.x, p.at.z) < st->road.width / 2 + 0.3f;
          CHECK(p.scale > (shrub ? 0.45f : 0.75f) && p.scale < (shrub ? 1.2f : 1.1f), "a tree at its real height, not stretched: %.2f", p.scale);
        }
      }
    CHECK(notOak == 0, "only the new trees are instanced: %ld others", notOak);
    CHECK(species.size() == 5, "oak, beech, field maple, hornbeam and silver birch are all instanced: %zu", species.size());
    CHECK(whole == pieces, "every tree is drawn whole (no sinking away): %ld of %ld", whole, pieces);
    CHECK(floating == 0, "no tree hangs over the land: %ld feet", floating);
    testBoles(*st, biomeKey(b));
    CHECK(onLine == 0, "no tree on the road or the worn line: %ld", onLine);
    // Every square's tile exists (its impostors and the switch to them come from it).
    long orphan = 0;
    const float per = st->scenery.soup.size() / kDetailChunk;
    std::map<std::pair<int, int>, int> tiles;
    for (const Tile& tl : st->scenery.soup.layout()) tiles[{tl.kx, tl.kz}]++;
    for (const DetailChunk& ck : d.chunks)
      orphan += !tiles.count({int(std::floor(float(ck.cx) / per)), int(std::floor(float(ck.cz) / per))});
    CHECK(orphan == 0, "every tree square lies in a tile of the scenery: %ld don't", orphan);
    // The triangles the riding camera would draw of them (all round it), at the worst point along the way.
    auto tris = [&](const std::string& n) { return hasPart(n) ? long(part(n).pos.size() / 3) : -1L; };
    long worst = 0;
    for (float sAt = st->road.first() + 50; sAt < st->road.last() - 50; sAt += 100) {
      const Vector3 eye = st->road.at(sAt).pos;
      long sum = 0;
      for (const DetailChunk& ck : d.chunks)
        for (const DetailRange& r : ck.ranges) {
          const std::string& name = d.kinds[size_t(r.kind)].part;
          const DetailKind& k = d.kinds[size_t(r.kind)];
          if (k.levelNear == kHouseNear) continue;
          const long t0 = tris(name), t1 = tris(name + "_mid") < 0 ? t0 : tris(name + "_mid");
          const long t2 = tris(name + "_far") < 0 ? t1 : tris(name + "_far");
          const Soup& s = d.blocks[size_t(r.block)].inst;
          for (int i = r.first; i < r.first + r.count; i++) {
            const DetailPiece p = unpack(s, size_t(i), r.kind);
            const float dd = std::hypot(p.at.x - eye.x, p.at.z - eye.z);
            if (dd > kLodDistance) continue;
            sum += dd < k.levelNear ? t0 : dd < k.levelLite ? t1 : t2;
          }
        }
      worst = std::max(worst, sum);
    }
    std::printf("  most instanced tree triangles round the camera: %.0fk\n", worst / 1000.0);
  }
  gTreesNew = false;
  auto old = stageOf(BiomeId::Spring, true);
  gTreesNew = true;
  long oldTrees = 0;
  for (const DetailChunk& ck : old->scenery.treeLayer.chunks)
    for (const DetailRange& r : ck.ranges) oldTrees += old->scenery.treeLayer.kinds[size_t(r.kind)].levelNear == kTreeNear ? r.count : 0;  // (not the houses, shrubs and props)
  CHECK(oldTrees == 0, "--trees old: the old trees, none instanced: %ld", oldTrees);
}

}  // namespace


// How many draws the floor's detail costs the scene pass, looking along the
// way from the rider's eye (the Xbox's cost in the woods is in its draws as
// much as its triangles). Every model and block given a stand-in handle, as
// the renderer would after uploading them.
struct DrawCounter : SceneSink {
  long draws = 0, instances = 0;
  void draw(const Mesh&, const Matrix&) override {}
  void setWater(bool) override {}
  void setSmooth(bool) override {}
  void setGhost(float) override {}
  std::map<unsigned, long> byModel;
  void drawDetail(const Mesh& m, const Mesh&, int, int count) override { draws++, instances += count, byModel[m.gpu]++; }
};
void testDrawCount() {
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Spring}) {
    auto st = stageOf(b, true);
    Detail& d = st->scenery.detail;
    unsigned id = 1;
    std::map<unsigned, std::string> names;
    for (DetailKind& k : d.kinds)
      for (int lod = 0; lod < 3; lod++) {
        k.mesh[lod].gpu = lod > 0 && !hasPart(k.part + (lod == 1 ? "_mid" : "_far")) ? k.mesh[lod - 1].gpu : id++;
        names[k.mesh[lod].gpu] = k.part + "/" + std::to_string(lod);
      }
    for (DetailBlock& bl : d.blocks) bl.mesh.gpu = id++;
    long worst = 0, sum = 0, n = 0;
    for (float sAt = st->road.first() + 50; sAt < st->road.last() - 50; sAt += 50) {
      const RoadPoint a = st->road.at(sAt), ahead = st->road.at(sAt + 8);
      Camera3D cam{};
      cam.position = {a.pos.x, a.pos.y + 1.6f, a.pos.z};
      cam.target = {ahead.pos.x, ahead.pos.y + 1.2f, ahead.pos.z};
      cam.up = {0, 1, 0}, cam.fovy = 60, cam.projection = CAMERA_PERSPECTIVE;
      const Matrix vp = MatrixMultiply(viewMatrix(cam), projectionMatrix(cam, 16.0f / 9, 0.1, 3000));
      DrawCounter c;
      drawDetail(d, c, Pass::Scene, cam.position, vp);
      if (c.draws > worst) {
        std::map<std::string, long> by;
        for (auto& [g, k] : c.byModel) by[names[g]] += k;
        std::printf("   at s %.0f: %ld draws:", sAt, c.draws);
        for (auto& [nm, k] : by) if (k >= 6) std::printf(" %s %ld", nm.c_str(), k);
        std::printf("\n");
      }
      worst = std::max(worst, c.draws), sum += c.draws, n++;
    }
    std::printf("%s mtb: floor detail draws looking along the way: %.0f on average, at most %ld\n", biomeKey(b), double(sum) / double(n), worst);
    // (Measured 2026-12-12: at most 381 in Spring, 355 in Autumn. Each costs ~6 us on the Xbox.)
    CHECK(worst < 450, "%s: floor detail draws at most %ld", biomeKey(b), worst);
    for (DetailKind& k : d.kinds)
      for (Mesh& m : k.mesh) m.gpu = 0;
    for (DetailBlock& bl : d.blocks) bl.mesh.gpu = 0;
  }
}

// What the nearest trees' leaves in clumps add (leaf_sprays.h), riding along:
// triangles over the same trees on flat cards. On the Xbox each million of
// them cost about 11 ms, over the two passes that draw them (2026-12-23).
void testTreeClumps() {
  struct Counter : DrawCounter {
    std::map<unsigned, long> extra;
    long more = 0;
    void drawDetail(const Mesh& m, const Mesh&, int, int count) override {
      if (auto it = extra.find(m.gpu); it != extra.end()) more += it->second * count, instances += count;
    }
  };
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Spring, BiomeId::Alpine}) {
    auto st = stageOf(b, true);
    Detail& d = st->scenery.treeLayer;
    Counter c;
    unsigned id = 1;
    for (DetailKind& k : d.kinds) {
      for (Mesh& m : k.mesh) m.gpu = id++;
      const Soup& full = part(k.part);
      if (!k.sway || std::none_of(full.mat.begin(), full.mat.end(), hasLeafClumps)) continue;
      k.spray.gpu = id++;
      c.extra[k.spray.gpu] = long(leafSprays(full).pos.size() / 3) - long(full.pos.size() / 3);
    }
    for (DetailBlock& bl : d.blocks) bl.mesh.gpu = id++;
    long worst = 0, sum = 0, n = 0;
    for (float sAt = st->road.first() + 50; sAt < st->road.last() - 50; sAt += 25, n++) {
      const RoadPoint a = st->road.at(sAt), ahead = st->road.at(sAt + 8);
      Camera3D cam{};
      cam.position = {a.pos.x, a.pos.y + 1.6f, a.pos.z};
      cam.target = {ahead.pos.x, ahead.pos.y + 1.2f, ahead.pos.z};
      cam.up = {0, 1, 0}, cam.fovy = 60, cam.projection = CAMERA_PERSPECTIVE;
      c.more = 0;
      drawDetail(d, c, Pass::Scene, cam.position, MatrixMultiply(viewMatrix(cam), projectionMatrix(cam, 16.0f / 9, 0.1, 3000)), 1e9f, false, nullptr, 0, kLodBand, true);
      worst = std::max(worst, c.more), sum += c.more;
    }
    std::printf("%s mtb: leaves in clumps add %.0fk triangles a pass on average, at most %.0fk\n", biomeKey(b), double(sum) / double(n) / 1e3, double(worst) / 1e3);
    // (leaf_sprays.h kFlutterMost: a corner's lever is 255 half centimetres at most.)
    float largest = 0;
    for (const DetailChunk& ch : d.chunks)
      for (const DetailRange& r : ch.ranges)
        for (int i = 0; d.kinds[size_t(r.kind)].spray.gpu && i < r.count; i++)
          largest = std::max(largest, d.blocks[size_t(r.block)].inst.nrm[size_t(r.first + i)].y);
    std::printf("%s mtb: its largest leafy tree is %.2f times its model\n", biomeKey(b), double(largest));
    CHECK(largest > 0 && 255 * 0.005f * kFlutterTurn * largest <= kFlutterMost, "%s: leaves flutter further than the culling allows for", biomeKey(b));
    CHECK(sum > 0 && worst < 450000, "%s: the clumps add %ld triangles", biomeKey(b), worst);
    for (DetailKind& k : d.kinds) {
      for (Mesh& m : k.mesh) m.gpu = 0;
      k.spray.gpu = 0;
    }
    for (DetailBlock& bl : d.blocks) bl.mesh.gpu = 0;
  }
}

int main() {
  preloadParts();
  testPlacementMatchesTheSoup();
  testPacking();
  testWoodsFloor();
  testTreeLayer();
  testDrawCount();
  testTreeClumps();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("detail: all passed\n");
  return failures ? 1 : 0;
}

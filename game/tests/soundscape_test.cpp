// What can be heard where (soundscape.h), on real stages: water heard only
// near water and loudest beside it, wind in the leaves in the woods, open
// wind on the tops, and the trail's surfaces as each biome's ground is.
//
//   soundscape_test          run the checks
//   soundscape_test --print  also print each stage's soundscape every 40 m
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

#include "biome.h"
#include "course.h"
#include "meshes.h"
#include "stage.h"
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

static std::unique_ptr<Stage> stageFor(BiomeId biome, Bike bike, unsigned seed) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed;
  spec.scenery = int(biome) + 1;
  spec.bike = int(bike);
  Journey j(spec, false);
  return buildStage(j.nextCourse(), 0, true, 1);
}

struct Summary {
  float woods = 0, open = 0, brook = 0, river = 0, falls = 0, surf = 0, lake = 0;  // means
  float maxBrook = 0, maxRiver = 0, maxFalls = 0, maxSurf = 0, maxLake = 0;
  std::map<Surface, int> surfaces;
  int n = 0;
};

static Summary summarise(const Soundscape& ss) {
  Summary m;
  for (const PlaceSound& p : ss.pts) {
    m.woods += p.woods, m.open += p.open, m.brook += p.brook, m.river += p.river, m.falls += p.falls, m.surf += p.surf, m.lake += p.lake;
    m.maxBrook = std::max(m.maxBrook, p.brook), m.maxRiver = std::max(m.maxRiver, p.river), m.maxFalls = std::max(m.maxFalls, p.falls);
    m.maxSurf = std::max(m.maxSurf, p.surf), m.maxLake = std::max(m.maxLake, p.lake);
    m.surfaces[p.surface]++, m.n++;
    for (float v : {p.woods, p.open, p.brook, p.river, p.falls, p.surf, p.lake}) CHECK(std::isfinite(v) && v >= 0 && v <= 1, "level %f", v);
    for (float v : {p.brookPan, p.riverPan, p.fallsPan, p.surfPan, p.lakePan}) CHECK(std::isfinite(v) && v >= -1 && v <= 1, "pan %f", v);
  }
  if (m.n) {
    float k = 1.0f / float(m.n);
    m.woods *= k, m.open *= k, m.brook *= k, m.river *= k, m.falls *= k, m.surf *= k, m.lake *= k;
  }
  return m;
}

int main(int argc, char** argv) {
  const bool print = argc > 1 && std::strcmp(argv[1], "--print") == 0;
  preloadParts();
  std::map<BiomeId, Summary> trail;
  const char* only = argc > 2 ? argv[2] : nullptr;
  for (int b = 0; b < kRideBiomes; b++) {
    if (only && std::strcmp(only, biome(BiomeId(b)).key) != 0) continue;
    for (Bike bike : {Bike::Mtb, Bike::Road}) {
      if (bike == Bike::Road && b != int(BiomeId::Alpine) && b != int(BiomeId::Coast) && b != int(BiomeId::Sakura)) continue;
      const BiomeId id = BiomeId(b);
      auto t0 = std::chrono::steady_clock::now();
      auto st = stageFor(id, bike, 7);
      const Soundscape& ss = st->sound;
      CHECK(!ss.empty(), "%s: a soundscape", biome(id).key);
      CHECK(st->scenery.treeSpots.empty(), "%s: the tree list is dropped once used", biome(id).key);
      CHECK(ss.first <= 0 && ss.first + ss.step * float(ss.pts.size()) >= st->course.length, "%s covers the course", biome(id).key);
      Summary m = summarise(ss);
      float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("%-10s %s  woods %.2f open %.2f | brook %.2f/%.2f river %.2f/%.2f falls %.2f/%.2f surf %.2f/%.2f lake %.2f/%.2f | ",
                  biome(id).key, bike == Bike::Mtb ? "mtb " : "road", m.woods, m.open, m.brook, m.maxBrook, m.river, m.maxRiver,
                  m.falls, m.maxFalls, m.surf, m.maxSurf, m.lake, m.maxLake);
      for (auto& [s, n] : m.surfaces) std::printf("%s %d%% ", surfaceName(s), int(100.0f * float(n) / float(m.n)));
      std::printf("(stage %.0f ms)\n", ms);
      if (bike == Bike::Road) CHECK(m.surfaces.size() == 1 && m.surfaces.count(Surface::Tarmac), "%s: a road is tarmac", biome(id).key);
      else trail[id] = m;
      if (print)
        for (size_t i = 0; i < ss.pts.size(); i += 10) {
          const PlaceSound& p = ss.pts[i];
          std::printf("   %6.0f m  woods %.2f open %.2f brook %.2f(%+.1f) river %.2f(%+.1f) falls %.2f(%+.1f) surf %.2f(%+.1f) lake %.2f(%+.1f) %s\n",
                      ss.first + ss.step * float(i), p.woods, p.open, p.brook, p.brookPan, p.river, p.riverPan, p.falls, p.fallsPan, p.surf,
                      p.surfPan, p.lake, p.lakePan, surfaceName(p.surface));
        }
    }
  }
  // Each place as it is.
  auto has = [&](BiomeId b, Surface s) { return trail[b].surfaces.count(s) > 0; };
  CHECK(trail[BiomeId::Autumn].woods > 0.6f, "the autumn woods are woods: %.2f", trail[BiomeId::Autumn].woods);
  CHECK(trail[BiomeId::Spring].woods > 0.6f, "the spring woods are woods: %.2f", trail[BiomeId::Spring].woods);
  CHECK(trail[BiomeId::Rainforest].woods > 0.6f, "the rainforest is woods: %.2f", trail[BiomeId::Rainforest].woods);
  CHECK(trail[BiomeId::Dunes].woods > 0.15f && trail[BiomeId::Dunes].woods < trail[BiomeId::Autumn].woods, "the Schoorl dunes: pine woods and open dune: %.2f", trail[BiomeId::Dunes].woods);
  CHECK(trail[BiomeId::Moor].open > trail[BiomeId::Autumn].open, "the moor is more open than the woods");
  CHECK(trail[BiomeId::CoastPath].maxSurf > 0.5f, "the coast path hears the sea: %.2f", trail[BiomeId::CoastPath].maxSurf);
  CHECK(trail[BiomeId::Dunes].maxSurf == 0 && trail[BiomeId::Canyon].maxSurf == 0, "no sea inland");
  CHECK(trail[BiomeId::Rainforest].maxFalls > 0.5f, "the rainforest's waterfalls: %.2f", trail[BiomeId::Rainforest].maxFalls);
  CHECK(trail[BiomeId::Canyon].maxFalls == 0, "no waterfalls in the canyon");
  CHECK(has(BiomeId::Winter, Surface::Snow) && !has(BiomeId::Winter, Surface::Mud), "snow in winter");
  CHECK(has(BiomeId::Dunes, Surface::Sand), "sand in the dunes");
  CHECK(has(BiomeId::Autumn, Surface::Leaves), "leaves in the autumn woods");
  CHECK(has(BiomeId::Tuscany, Surface::Gravel), "gravel in Tuscany");
  // Water is loud only near water: most of a stage it's quiet.
  for (auto& [b, m] : trail) CHECK(m.brook < 0.5f && m.falls < 0.5f, "%s: water everywhere (brook %.2f falls %.2f)", biome(b).key, m.brook, m.falls);

  // at(): blends between points, holds at the ends.
  Soundscape ss;
  ss.first = 0, ss.step = 4;
  PlaceSound a, b;
  a.brook = 0, b.brook = 1, a.surface = Surface::Dirt, b.surface = Surface::Wood;
  ss.pts = {a, b};
  CHECK(std::fabs(ss.at(1).brook - 0.25f) < 1e-5f, "blend");
  CHECK(ss.at(1).surface == Surface::Dirt && ss.at(3).surface == Surface::Wood, "nearest surface");
  CHECK(ss.at(-50).brook == 0 && ss.at(50).brook == 1, "held at the ends");

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("soundscape: all good\n");
  return failures ? 1 : 0;
}

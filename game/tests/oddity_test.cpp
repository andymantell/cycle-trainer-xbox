// What a trail comes upon by the way (scenery.cpp naturalOddities): each
// where it could be, and none of it where the rider goes.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "meshes.h"
#include "obstacle.h"
#include "stage.h"
#include "workout.h"

static int fails = 0;
#define CHECK(x)                                          \
  do {                                                    \
    if (!(x)) std::printf("FAIL %d: %s\n", __LINE__, #x), fails++; \
  } while (0)

static Course trailIn(BiomeId b, unsigned seed) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = seed, spec.bike = int(Bike::Mtb);
  WorkoutStream stream(spec);
  Course c = makeCourse("t", trailify(stream.nextStage(3000), seed), 0, seed);
  c.biome = b, c.bike = Bike::Mtb, c.roadWidth = bikeWidth(Bike::Mtb), c.obstacleLevel = kObstaclesFull;
  return c;
}

int main() {
  preloadParts();
  int kinds[3] = {};
  for (BiomeId b : {BiomeId::Autumn, BiomeId::Fjord, BiomeId::Rainforest, BiomeId::Canyon, BiomeId::Winter}) {
    auto st = buildStage(trailIn(b, 2), 0, true, 1);
    const Course& c = st->course;
    float last[3] = {-1e9f, -1e9f, -1e9f};
    for (const Scenery::Oddity& o : st->scenery.oddities) {
      kinds[int(o.kind)]++;
      CHECK(o.s > 60 && o.s < c.length - 60);
      CHECK(!st->terrain->form.bridgeAt(o.s, 4));
      if (o.kind == Scenery::Oddity::SteppingStones) continue;
      CHECK(!obstacleAt(c, o.s, 5));
      CHECK(o.s - last[int(o.kind)] > 1000);
      last[int(o.kind)] = o.s;
      if (o.kind == Scenery::Oddity::LowTrunk) CHECK(o.room >= kDuckClear && o.room <= kDuckClear + 0.36f);
      if (o.kind == Scenery::Oddity::Squeeze) CHECK(o.room > 1.1f && o.room < 1.4f);
      // Nothing solid where the rider goes: 0.4 m each side of the line, from
      // the hubs to the helmet. (Leaves brush past.)
      const RoadPoint rp = st->road.at(o.s);
      int in = 0;
      const Detail& d = st->scenery.detail;
      for (const DetailChunk& ch : d.chunks)
        for (const DetailRange& r : ch.ranges) {
          if (d.kinds[size_t(r.kind)].part.rfind("rock_", 0) != 0) continue;
          for (int i = r.first; i < r.first + r.count; i++) {
            const Soup& inst = d.blocks[size_t(r.block)].inst;
            DetailPiece p;
            p.at = inst.pos[size_t(i)], p.yaw = inst.nrm[size_t(i)].x, p.scale = inst.nrm[size_t(i)].y, p.tilt = inst.nrm[size_t(i)].z;
            p.tiltAxis = {inst.uv[size_t(i)].x, 0, inst.uv[size_t(i)].y};
            if (Vector3Distance(p.at, rp.pos) > 5) continue;
            for (const Vector3& v : part(d.kinds[size_t(r.kind)].part).pos) {
              const Vector3 q = Vector3Subtract(detailPoint(p, v), rp.pos);
              in += std::fabs(Vector3DotProduct(q, rp.right)) < 0.4f && std::fabs(Vector3DotProduct(q, rp.forward)) < 1.5f && q.y > 0.35f && q.y < 1.9f;
            }
          }
        }
      CHECK(in == 0);
    }
    if (b == BiomeId::Winter) CHECK(st->scenery.oddities.empty());
    std::printf("%s: %zu\n", biome(b).name, st->scenery.oddities.size());
  }
  for (int k : kinds) CHECK(k > 0);
  std::printf("stones %d, trunks %d, squeezes %d\n", kinds[0], kinds[1], kinds[2]);
  return fails ? 1 : 0;
}

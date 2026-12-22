// The kinds of trail (trail_character.h): each rides as its name says, on
// average over many stages, and none of them is a line that couldn't be
// ridden. No window or GPU.
#include <cmath>
#include <cstdio>

#include "biome.h"
#include "landform.h"
#include "obstacle.h"
#include "road.h"
#include "stage.h"
#include "trail_character.h"
#include "workout.h"

static int failures = 0;
#define CHECK(c, ...)                                             \
  do {                                                            \
    if (!(c)) {                                                   \
      std::printf("FAIL line %d: %s  ", __LINE__, #c);            \
      std::printf(__VA_ARGS__), std::printf("\n"), failures++;    \
    }                                                             \
  } while (0)

int main() {
  struct Sum {
    int stages = 0;
    double metres = 0, bending = 0, tight = 0, pins = 0, dug = 0, rough = 0;
  } sum[4];
  for (Mode mode : {Mode::Rolling, Mode::Climb}) {
    for (BiomeId b : {BiomeId::Autumn, BiomeId::Canyon, BiomeId::Moor, BiomeId::Fjord, BiomeId::Winter, BiomeId::CoastPath}) {
      for (unsigned seed = 1; seed <= 4; seed++) {
        WorkoutSpec spec = defaultSpec(mode);
        spec.seed = seed, spec.bike = 1, spec.scenery = int(b) + 1, spec.obstacles = 2;
        Journey j(spec, false);
        for (int k = 0; k < 2; k++) {
          Course c = j.nextCourse();
          const TrailCharacter kind = trailCharacter(c);
          if (b == BiomeId::CoastPath) CHECK(kind == TrailCharacter::Mixed, "a coast path is laid as it is");
          if (biome(b).snowy) CHECK(kind != TrailCharacter::Tech || c.isClimb(), "roots and rock under the snow");
          if (kind == TrailCharacter::Switchback) CHECK(c.isClimb(), "%s isn't a climb", c.name.c_str());
          const Road road = buildRoad(c, 160, 160);
          addObstacles(c, planObstacles(c, road, planLandform(c, road)));
          Sum& s = sum[int(kind)];
          s.stages++, s.metres += c.length;
          for (int i = int(road.lead) + 2; i + 2 < int(road.lead + c.length); i++) {
            const Vector3 p = road.pts[size_t(i - 2)].forward, q = road.pts[size_t(i + 2)].forward;
            const float turn = std::fabs(std::atan2(p.x * q.z - p.z * q.x, p.x * q.x + p.z * q.z)) / 4;
            s.bending += turn > 1.0f / 24, s.tight += turn > 1.0f / 8.5f, s.pins += road.pts[size_t(i)].hairpin > 0.3f;
            CHECK(turn < 1.0f / 3.0f, "%s seed %u at %d: a bend of %.1f m", biome(b).key, seed, i, 1 / turn);
          }
          for (const Obstacle& o : c.obstacles)
            (o.kind == ObstacleKind::Rollers || o.kind == ObstacleKind::Whoops || o.kind == ObstacleKind::Tabletop ? s.dug : s.rough) += 1;
        }
      }
    }
  }
  const char* names[4] = {"mixed", "flow", "technical", "switchback"};
  for (int k = 0; k < 4; k++) {
    Sum& s = sum[k];
    CHECK(s.stages > 3, "only %d %s stages", s.stages, names[k]);
    const double km = std::max(1.0, s.metres) / 1000;
    s.bending /= km, s.tight /= km, s.pins /= km, s.dug /= km, s.rough /= km;
    std::printf("%-10s %2d stages; a km has %3.0f m of bends, %3.0f m tight, %3.0f m of hairpins, %.1f dug humps, %.1f other obstacles\n", names[k], s.stages,
                s.bending, s.tight, s.pins, s.dug, s.rough);
  }
  const Sum &mixed = sum[0], &flow = sum[1], &tech = sum[2], &climb = sum[3];
  CHECK(flow.dug > 1.3 * flow.rough && flow.dug > 2 * mixed.dug, "a flow trail of %.1f humps and %.1f others", flow.dug, flow.rough);
  CHECK(tech.rough > 3 * tech.dug && tech.rough > 1.3 * mixed.rough, "a technical trail of %.1f humps and %.1f others", tech.dug, tech.rough);
  CHECK(tech.tight > 1.4 * flow.tight, "technical %.0f m tight, flow %.0f", tech.tight, flow.tight);
  CHECK(climb.pins > 1.5 * mixed.pins, "a switchback climb with %.0f m of hairpins a km, mixed %.0f", climb.pins, mixed.pins);
  if (failures) return std::printf("%d FAILED\n", failures), 1;
  std::printf("trail_character: OK\n");
  return 0;
}

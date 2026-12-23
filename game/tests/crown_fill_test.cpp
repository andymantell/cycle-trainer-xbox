// Distant trees as full as near ones (crown_fill.h): the table is about
// models that exist, by shares that keep a leaf looking like a leaf; a grown
// twin has the same triangles, its bark where it was and its leaves k times
// the size. (How much each covers is measured by tools/plants/crown_fill.cpp,
// which writes the table.)
#include <cmath>
#include <cstdio>
#include <string>

#include "crown_fill.h"
#include "crown_fill_table.h"
#include "meshes.h"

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

static double leafArea(const Soup& s) {
  double a = 0;
  for (size_t i = 0; i + 2 < s.pos.size(); i += 3)
    if (s.uv[i].x > 0.0942f && s.uv[i + 1].x > 0.0942f && s.uv[i + 2].x > 0.0942f)
      a += double(Vector3Length(Vector3CrossProduct(Vector3Subtract(s.pos[i + 1], s.pos[i]), Vector3Subtract(s.pos[i + 2], s.pos[i])))) / 2;
  return a;
}

int main() {
  preloadParts();
  for (const CrownFill& c : kCrownFill)
    for (int level : {1, 2}) {
      const std::string name = std::string(c.model) + (level == 1 ? "_mid" : "_far");
      CHECK(hasPart(c.model) && hasPart(name), "no model %s", name.c_str());
      const float k = crownFill(c.model, level);
      CHECK(k >= 0.8f && k <= 1.7f, "%s grown by %.2f", name.c_str(), double(k));
      const Soup &was = part(name), now = fillCrown(was, k);
      CHECK(was.pos.size() == now.pos.size(), "%s: another number of triangles", name.c_str());
      long moved = 0;
      for (size_t i = 0; i + 2 < was.pos.size(); i += 3)
        if (was.uv[i].x < 0.09f)
          for (size_t j = i; j < i + 3; j++) moved += Vector3DistanceSqr(was.pos[j], now.pos[j]) > 0;
      CHECK(moved == 0, "%s: %ld corners of bark moved", name.c_str(), moved);
      const double a = leafArea(was), b = leafArea(now);
      CHECK(a > 0 && std::fabs(b / a - double(k * k)) < 0.01, "%s: its leaves %.3f times the area, by %.2f", name.c_str(), b / a, double(k));
    }
  CHECK(crownFill("silverbirch_0", 0) == 1 && crownFill("rock_0", 2) == 1, "the full model and what isn't a tree stay as they are");
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("crown fill: all passed\n");
  return failures ? 1 : 0;
}

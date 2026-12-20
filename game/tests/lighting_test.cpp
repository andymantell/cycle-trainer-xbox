// The tone curves (lighting.h, the same numbers as d3d12/tone.hlsli): each
// inverse undoes its curve; the filmic one puts mid grey where the old one
// did, sinks the shade (the toe) and still reaches white.
#include <cmath>
#include <cstdio>

#include "lighting.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)

int main() {
  // Round trips over the display range.
  for (float y = 0.01f; y < 0.98f; y += 0.01f) {
    CHECK(std::fabs(tone::old(tone::oldInverse(y)) - y) < 1e-3f);
    CHECK(std::fabs(tone::film(tone::filmInverse(y)) - y) < 1e-3f);
  }
  // Rising everywhere.
  float last = -1;
  for (float c = 0; c < 20; c += 0.01f) {
    const float v = tone::film(c);
    CHECK(v >= last);
    last = v;
  }
  // Mid grey where it was (to 2%), the shade darker, white reached.
  const float midOld = tone::old(0.18f), midFilm = tone::film(0.18f);
  const float shadeOld = tone::old(0.04f), shadeFilm = tone::film(0.04f);
  std::printf("mid grey %.3f -> %.3f, shade (0.04) %.3f -> %.3f, 4.0 %.3f -> %.3f\n", midOld, midFilm, shadeOld, shadeFilm,
              tone::old(4.0f), tone::film(4.0f));
  CHECK(std::fabs(midFilm - midOld) < 0.02f * midOld);
  CHECK(shadeFilm < 0.85f * shadeOld);
  CHECK(tone::film(20.0f) > 0.99f);

  // untone follows the switch.
  gToneFilm = false;
  const float a = tone::untone(200);
  gToneFilm = true;
  const float b = tone::untone(200);
  CHECK(std::fabs(tone::old(a) - std::pow(200 / 255.0f, 2.2f)) < 1e-3f);
  CHECK(std::fabs(tone::film(b) - std::pow(200 / 255.0f, 2.2f)) < 1e-3f);

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("lighting: all passed\n");
  return failures ? 1 : 0;
}

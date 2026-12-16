// The erosion filter (core/erosion.h): nothing on the flat, gullies across a
// slope (not along it), the land's mean height kept, the same answer every
// time, and steeper slopes cut deeper. With EROSION_SHADE=<dir> it also
// writes hillshades of a test hill range before and after, to look at.
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "erosion.h"
#include "noise.h"
#include "stb_image_write.h"

static int failures = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) std::printf("FAIL line %d: %s\n", __LINE__, #c), failures++; \
  } while (0)

namespace {

// A plane rising to +x at `slope`, eroded.
float plane(float x, float z, float slope, uint32_t seed = 7) {
  return slope * x + erode(x, z, Vector2{slope, 0}, seed).dh;
}

// Spread of heights along a line through the eroded plane.
float spread(float slope, bool across) {
  double sum = 0, sum2 = 0;
  const int n = 2000;
  for (int i = 0; i < n; ++i) {
    const float t = i * 0.8f;
    const float x = across ? 400.0f : t, z = across ? t : 400.0f;
    const double d = plane(x, z, slope) - slope * x;
    sum += d;
    sum2 += d * d;
  }
  const double mean = sum / n;
  return float(std::sqrt(std::max(0.0, sum2 / n - mean * mean)));
}

// Test hills: broad fbm valleys and ridges, 3 m a sample like the stage land.
// The broad shape the gullies follow, and the small bumps laid on after.
float hills(float x, float z) { return 380.0f * fbm(x / 1600.0f, z / 1600.0f, 11, 4); }
float bumps(float x, float z) { return 1.5f * fbm(x / 60.0f, z / 60.0f, 12, 3); }

void hillshade(const std::vector<float>& h, int n, float cell, const std::string& path) {
  std::vector<unsigned char> px(size_t(n) * n);
  const float lx = -0.5f, ly = 0.707f, lz = -0.5f;  // sun at 45 degrees from the north-west, as maps do
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int i0 = std::max(i - 1, 0), i1 = std::min(i + 1, n - 1);
      const int j0 = std::max(j - 1, 0), j1 = std::min(j + 1, n - 1);
      const float gx = (h[j * n + i1] - h[j * n + i0]) / ((i1 - i0) * cell);
      const float gz = (h[j1 * n + i] - h[j0 * n + i]) / ((j1 - j0) * cell);
      const float nx = -gx, ny = 1, nz = -gz, len = std::sqrt(nx * nx + ny * ny + nz * nz);
      const float lit = std::max(0.0f, (nx * lx + ny * ly + nz * lz) / len);
      px[j * n + i] = (unsigned char)std::lround(lit * 255);
    }
  stbi_write_jpg(path.c_str(), n, n, 1, px.data(), 92);
}

}  // namespace

int main() {
  // Flat: nothing.
  for (float x = 0; x < 500; x += 37) CHECK(erode(x, x * 0.7f, Vector2{0, 0}, 3).dh == 0);

  // A slope gets gullies across it (heights change along the contour) and
  // hardly any along the fall line.
  const float acrossSpread = spread(0.5f, true), alongSpread = spread(0.5f, false);
  std::printf("slope 0.5: spread across %.2f m, along %.2f m\n", acrossSpread, alongSpread);
  CHECK(acrossSpread > 2.0f);
  CHECK(acrossSpread > 1.15f * alongSpread);

  // Steeper is deeper; a gentle moor slope gets only runnels.
  const float gentle = spread(0.08f, true), steep = spread(0.8f, true);
  std::printf("spread across: slope 0.08 %.2f m, 0.8 %.2f m\n", gentle, steep);
  CHECK(gentle < 1.0f);
  CHECK(steep > 3.0f * gentle);
  CHECK(steep < 40.0f);

  // Only ever cut, and by no more than the biggest gullies' depth.
  double mean = 0;
  int count = 0, bad = 0;
  for (float z = 0; z < 2000; z += 7.3f)
    for (float x = 0; x < 2000; x += 41) {
      const float dh = erode(x, z, Vector2{0.4f, 0.2f}, 5).dh;
      if (!(dh <= 0 && dh > -ErosionParams{}.spacing * ErosionParams{}.depth * 2)) bad++;
      mean += dh;
      ++count;
    }
  mean /= count;
  CHECK(bad == 0);
  std::printf("mean change on a 0.45 slope: %.2f m\n", mean);
  CHECK(mean < -1 && mean > -25);

  // The same answer each time; another seed, other gullies.
  CHECK(erode(123.4f, 567.8f, Vector2{0.3f, -0.2f}, 9).dh == erode(123.4f, 567.8f, Vector2{0.3f, -0.2f}, 9).dh);
  CHECK(erode(123.4f, 567.8f, Vector2{0.3f, -0.2f}, 9).dh != erode(123.4f, 567.8f, Vector2{0.3f, -0.2f}, 10).dh);

  // Creases: gully floors +, spurs -, within -1..1.
  float lo = 1, hi = -1;
  for (float z = 0; z < 400; z += 2) {
    const float c = erode(300, z, Vector2{0.5f, 0}, 7).crease;
    lo = std::min(lo, c), hi = std::max(hi, c);
  }
  CHECK(lo >= -1 && hi <= 1 && lo < -0.3f && hi > 0.3f);

  // Hillshades to look at, before and after.
  if (const char* dir = std::getenv("EROSION_SHADE")) {
    const int n = 1024;
    const float cell = 3;
    std::vector<float> before(size_t(n) * n), after(size_t(n) * n), crease(size_t(n) * n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const float x = i * cell, z = j * cell, e = 0.5f;
        const float h = hills(x, z);
        const Vector2 g{(hills(x + e, z) - hills(x - e, z)) / (2 * e), (hills(x, z + e) - hills(x, z - e)) / (2 * e)};
        const Eroded r = erode(x, z, g, 11);
        before[j * n + i] = h + bumps(x, z);
        after[j * n + i] = h + r.dh + bumps(x, z);
        crease[j * n + i] = r.crease;
      }
    hillshade(before, n, cell, std::string(dir) + "/erosion-before.jpg");
    hillshade(after, n, cell, std::string(dir) + "/erosion-after.jpg");
    std::vector<unsigned char> px(size_t(n) * n);
    for (size_t k = 0; k < px.size(); ++k) px[k] = (unsigned char)std::lround((crease[k] * 0.5f + 0.5f) * 255);
    stbi_write_jpg((std::string(dir) + "/erosion-crease.jpg").c_str(), n, n, 1, px.data(), 92);
    std::printf("hillshades written to %s\n", dir);
  }

  if (failures) std::printf("%d failures\n", failures);
  else std::printf("ok\n");
  return failures ? 1 : 0;
}

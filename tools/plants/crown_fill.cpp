// Writes game/core/crown_fill_table.h (core/crown_fill.h): how much the leaf
// cards of each tree's "_mid" and "_far" twins must grow for the twin to
// cover as much of the picture as the full model. Each model is drawn flat,
// cut out by its atlas's mask, from six bearings at a rider's level view, and
// the covered area compared.
//
//   cmake --build <build> --target crown_fill
//   <build>/crown_fill game/core/crown_fill_table.h   (from the repo's root)
//
// Run it again when a tree's model or mask changes. It takes some ten seconds.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "crown_fill.h"
#include "material.h"
#include "meshes.h"
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace {
constexpr float kPixel = 0.05f;  // metres
constexpr int kBearings = 6;
constexpr float kMost = 1.6f, kLeast = 0.85f;  // (past these the leaves are plainly the wrong size)

// The trees' own atlases (a model of anything else has no crown to keep).
const char* const kTrees[] = {"oak", "beech", "hornbeam", "maple", "silverbirch", "oakau", "beechau", "hornbeamau", "mapleau", "silverbirchau", "gavilan", "virola",
                              "ceiba", "almendro", "downybirch", "rowan", "yoshino", "olivetree", "thorn", "tortilis", "yfever", "kunzea", "sequoia", "spruce", "larch",
                              "snowspruce", "sugi", "ccypress", "radiata", "arolla", "nordpine", "corsican", "umbrella", "snowscots", "osteo", "edulis"};
bool treesMaterial(uint8_t m) {
  if (!isPlantMaterial(m)) return false;
  for (const char* t : kTrees)
    if (std::string(t) == kPlantAtlases[m - kPlantMaterial]) return true;
  return false;
}

struct Mask {
  int w = 0, h = 0;
  std::vector<unsigned char> a;
};
std::map<int, Mask> gMasks;

float covers(const Soup& s) {
  BoundingBox b{{1e9f, 1e9f, 1e9f}, {-1e9f, -1e9f, -1e9f}};
  for (const Vector3& p : s.pos) b.min = Vector3Min(b.min, p), b.max = Vector3Max(b.max, p);
  const float half = std::hypot(std::max(-b.min.x, b.max.x), std::max(-b.min.z, b.max.z));
  const int w = int(2 * half / kPixel) + 3, h = int((b.max.y - b.min.y) / kPixel) + 3;
  long n = 0;
  std::vector<char> on(size_t(w) * size_t(h));
  for (int turn = 0; turn < kBearings; turn++) {
    std::fill(on.begin(), on.end(), char(0));
    const float cs = std::cos(float(turn) * PI / kBearings), sn = std::sin(float(turn) * PI / kBearings);
    for (size_t i = 0; i + 2 < s.pos.size(); i += 3) {
      float x[3], y[3];
      for (size_t k = 0; k < 3; k++) {
        const Vector3 p = s.pos[i + k];
        x[k] = (p.x * cs + p.z * sn + half) / kPixel, y[k] = (p.y - b.min.y) / kPixel;
      }
      const float area = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
      if (std::fabs(area) < 1e-6f) continue;
      const auto m = gMasks.find(s.mat.empty() ? -1 : int(s.mat[i]));
      const int x0 = std::max(0, int(std::min({x[0], x[1], x[2]}))), x1 = std::min(w - 1, int(std::max({x[0], x[1], x[2]})));
      const int y0 = std::max(0, int(std::min({y[0], y[1], y[2]}))), y1 = std::min(h - 1, int(std::max({y[0], y[1], y[2]})));
      for (int py = y0; py <= y1; py++)
        for (int px = x0; px <= x1; px++) {
          char& at = on[size_t(py) * size_t(w) + size_t(px)];
          if (at) continue;
          const float cx = float(px) + 0.5f, cy = float(py) + 0.5f;
          const float u = ((x[1] - cx) * (y[2] - cy) - (y[1] - cy) * (x[2] - cx)) / area, v = ((x[2] - cx) * (y[0] - cy) - (y[2] - cy) * (x[0] - cx)) / area,
                      t = 1 - u - v;
          if (u < 0 || v < 0 || t < 0) continue;
          if (m != gMasks.end()) {
            const Mask& k = m->second;
            float tu = u * s.uv[i].x + v * s.uv[i + 1].x + t * s.uv[i + 2].x, tv = u * s.uv[i].y + v * s.uv[i + 1].y + t * s.uv[i + 2].y;
            tu -= std::floor(tu), tv -= std::floor(tv);
            if (k.a[size_t(std::min(k.h - 1, int(tv * float(k.h)))) * size_t(k.w) + size_t(std::min(k.w - 1, int(tu * float(k.w))))] < 128) continue;
          }
          at = 1;
          n++;
        }
    }
  }
  return float(n) * kPixel * kPixel / kBearings;
}

struct Row {
  std::string model;
  float k[2] = {1, 1}, was[2] = {1, 1}, now[2] = {1, 1};  // (shares of the full model's cover)
};
void measure(Row& r) {
  const float full = covers(part(r.model));
  const char* twin[2] = {"_mid", "_far"};
  for (int l = 0; l < 2; l++) {
    const Soup& s = part(r.model + twin[l]);
    r.was[l] = covers(s) / full;
    float lo = kLeast, hi = kMost;
    for (int step = 0; step < 7; step++) {
      const float k = (lo + hi) / 2;
      (covers(fillCrown(s, k)) < full ? lo : hi) = k;
    }
    r.k[l] = std::round((lo + hi) * 50) / 100;
    r.now[l] = covers(fillCrown(s, r.k[l])) / full;
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return std::printf("crown_fill <game/core/crown_fill_table.h>\n"), 1;
  preloadParts();
  std::vector<Row> rows;
  for (const auto& f : std::filesystem::directory_iterator(TRAINER_ROOT "/assets/models")) {
    const std::string name = f.path().stem().string();
    if (f.path().extension() != ".glb" || !hasPart(name + "_mid") || !hasPart(name + "_far")) continue;
    const Soup& s = part(name);
    size_t leaves = 0;
    for (size_t i = 0; i < s.mat.size() && i < s.uv.size(); i++) {
      if (!treesMaterial(s.mat[i])) continue;
      leaves += s.uv[i].x > 0.0942f;
      if (gMasks.count(s.mat[i])) continue;
      Mask& m = gMasks[s.mat[i]];
      const std::string file = std::string(TRAINER_ROOT "/assets/plants/textures/") + kPlantAtlases[s.mat[i] - kPlantMaterial] + "_mask.png";
      int n = 0;
      unsigned char* px = stbi_load(file.c_str(), &m.w, &m.h, &n, 1);
      if (px) m.a.assign(px, px + size_t(m.w) * size_t(m.h)), stbi_image_free(px);
      else gMasks.erase(s.mat[i]);
    }
    if (leaves * 10 > s.pos.size()) rows.push_back({name});
  }
  std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.model < b.model; });
  std::vector<std::thread> th;
  const size_t threads = std::max(1u, std::thread::hardware_concurrency());
  for (size_t t = 0; t < threads; t++)
    th.emplace_back([&, t] {
      for (size_t i = t; i < rows.size(); i += threads) measure(rows[i]);
    });
  for (std::thread& t : th) t.join();
  FILE* out = std::fopen(argv[1], "w");
  if (!out) return std::printf("can't write %s\n", argv[1]), 1;
  std::fprintf(out, "// Made by tools/plants/crown_fill.cpp: don't edit by hand.\n"
                    "// How much each tree's twins' leaf cards grow (core/crown_fill.h).\n#pragma once\n\n"
                    "struct CrownFill {\n  const char* model;\n  float mid, far_;  // (\"far\" is a macro on Windows)\n};\n\nconstexpr CrownFill kCrownFill[] = {\n");
  for (const Row& r : rows) {
    std::fprintf(out, "    {\"%s\", %.2ff, %.2ff},  // covered %.0f%% and %.0f%% of the full model's\n", r.model.c_str(), double(r.k[0]), double(r.k[1]), double(r.was[0] * 100),
                 double(r.was[1] * 100));
    std::printf("%-16s mid x%.2f %3.0f%% -> %3.0f%%   far x%.2f %3.0f%% -> %3.0f%%\n", r.model.c_str(), double(r.k[0]), double(r.was[0] * 100), double(r.now[0] * 100), double(r.k[1]),
                double(r.was[1] * 100), double(r.now[1] * 100));
  }
  std::fprintf(out, "};\n");
  std::fclose(out);
  return 0;
}

// The plant atlases a ride's first frame draws with are in before it: every
// one the meshes sent so far use was waited for (MeshBackend::settle) after
// they were sent. Else, with the renderer's pool of atlases (PR 287), the
// rider and what's near the start are drawn blank for the frames it takes to
// read them in (Xbox 84786e76: the first moor shots without the rider).
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>

#include "material.h"
#include "rl.h"
#include "stage_demo.h"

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
std::mutex M;
std::map<unsigned, std::set<int>> live;
std::map<int, int> refs;
std::set<int> settled;  // atlases waited for
unsigned nextId = 1;

std::set<int> atlasesOf(const Mesh& m) {
  std::set<int> s;
  if (m.materials && m.materialBytes)
    for (int i = 0; i < m.vertexCount; i++) {
      const int a = int(m.materials[i]) - kPlantMaterial;
      if (a >= 0 && a < kPlantLayers) s.insert(a);
    }
  return s;
}
void note(unsigned id, const std::set<int>& s) {
  for (int a : s)
    if (live[id].insert(a).second) refs[a]++;
}
unsigned upload(const Mesh& m) {
  std::lock_guard<std::mutex> l(M);
  const unsigned id = nextId++;
  note(id, atlasesOf(m));
  return id;
}
void unload(unsigned id) {
  std::lock_guard<std::mutex> l(M);
  for (int a : live[id]) refs[a]--;
  live.erase(id);
}
unsigned reserve(int) {
  std::lock_guard<std::mutex> l(M);
  const unsigned id = nextId++;
  live[id];
  return id;
}
void append(unsigned id, const Mesh& m, int) {
  std::lock_guard<std::mutex> l(M);
  note(id, atlasesOf(m));
}
bool settle(bool wait) {
  if (!wait) return false;
  std::lock_guard<std::mutex> l(M);
  for (auto& [a, n] : refs)
    if (n > 0) settled.insert(a);
  return true;
}
// Atlases in use that weren't waited for since they were first used.
std::string unsettled() {
  std::lock_guard<std::mutex> l(M);
  std::string s;
  for (auto& [a, n] : refs)
    if (n > 0 && !settled.count(a)) s += std::string(" ") + kPlantAtlases[a];
  return s;
}
}  // namespace

int main() {
  MeshBackend b;
  b.upload = upload, b.unload = unload, b.reserve = reserve, b.append = append, b.settle = settle;
  setMeshBackend(&b);
  for (const char* biome : {"moor", "canyon"}) {
    {
      std::lock_guard<std::mutex> l(M);
      settled.clear();
    }
    DemoOptions o;
    parseDemoOption("--biome", biome, o);
    parseDemoOption("--bike", "mtb", o);
    StageDemo demo;
    std::string err;
    CHECK(demo.build(o, &err), "%s: build: %s", biome, err.c_str());
    if (failures) break;
    std::string u = unsettled();
    CHECK(u.empty(), "%s: atlases not in at the ride's first frame:%s", biome, u.c_str());
    demo.warmUp(60);  // (a shot list's)
    u = unsettled();
    CHECK(u.empty(), "%s: atlases not in after a warm-up:%s", biome, u.c_str());
  }
  setMeshBackend(nullptr);
  if (failures) return 1;
  std::printf("plant settle: ok\n");
  return 0;
}

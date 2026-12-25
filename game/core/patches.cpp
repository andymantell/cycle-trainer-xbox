#include "patches.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>

#include "paths.h"

float gPatchError = 2;
float gMeshError = 1;

namespace {
bool load(const std::string& path, PatchModel& m) {
  std::ifstream in(path, std::ios::binary);
  uint32_t head[4];
  float box[7];  // the least corner, the size, the height
  if (!in.read(reinterpret_cast<char*>(head), sizeof head) || (std::memcmp(head, "PAT1", 4) != 0 && std::memcmp(head, "PAT2", 4) != 0)) return false;
  const float lift = head[3] == 1 ? 1.0f : 0.0f;  // (a tree's bole: its v an atlas higher, tools/plants/build_boles.py)
  const size_t words = std::memcmp(head, "PAT2", 4) == 0 ? 8 : 6;  // (with a photo of its own: where on it)
  if (head[1] > 0xffff || head[2] == 0 || head[2] > 0xffff) return false;
  if (!in.read(reinterpret_cast<char*>(box), sizeof box)) return false;
  std::vector<uint16_t> v(size_t(head[1]) * words);
  m.patches.resize(head[2]);
  m.index.resize(size_t(head[2]) * kPatchCorners);
  in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 2));
  in.read(reinterpret_cast<char*>(m.patches.data()), std::streamsize(m.patches.size() * sizeof(Patch)));
  if (!in.read(reinterpret_cast<char*>(m.index.data()), std::streamsize(m.index.size() * 2))) return false;
  for (uint16_t i : m.index)
    if (i >= head[1]) return false;
  for (size_t i = 0; i < v.size(); i += words) {
    const Vector3 p{box[0] + box[3] * float(v[i]) / 65535.0f, box[1] + box[4] * float(v[i + 1]) / 65535.0f, box[2] + box[5] * float(v[i + 2]) / 65535.0f};
    const float a = float(int16_t(v[i + 3])) / 32767.0f, b = float(int16_t(v[i + 4])) / 32767.0f;
    Vector3 n{a, b, 1 - std::fabs(a) - std::fabs(b)};
    if (n.z < 0) n.x = (1 - std::fabs(b)) * (a >= 0 ? 1.0f : -1.0f), n.y = (1 - std::fabs(a)) * (b >= 0 ? 1.0f : -1.0f);
    m.pos.push_back(p);
    m.nrm.push_back(Vector3Normalize(n));
    if (words == 8) m.uv.push_back({float(v[i + 6]) / 65535.0f, float(v[i + 7]) / 65535.0f - lift});
    else m.uv.push_back({float(v[i + 5]) / 65535.0f, -(1 + std::clamp(p.y / box[6], 0.0f, 1.0f))});
  }
  for (const Patch& p : m.patches)
    for (const float* b : {p.self, p.coarser, p.ball}) m.reach = std::max(m.reach, Vector3Length({b[0], b[1], b[2]}) + b[3]);
  return true;
}
}  // namespace

const PatchModel* patchModel(const std::string& name) {
  static std::mutex lock;
  static std::map<std::string, std::unique_ptr<PatchModel>> made;
  std::lock_guard<std::mutex> g(lock);
  auto it = made.find(name);
  if (it == made.end()) {
    auto m = std::make_unique<PatchModel>();
    std::string file = name;  // (an autumn tree's bole has its spring one's shape: "oakaubole_1" is "oakbole_1")
    if (const size_t au = file.find("aubole_"); au != std::string::npos) file.erase(au, 2);
    if (!load(dataRoot() + "/assets/models/" + file + ".patches", *m)) m.reset();
    it = made.emplace(name, std::move(m)).first;
  }
  return it->second.get();
}

PatchView patchView(float lines, float fovy, float most) { return {lines * 0.5f / std::tan(fovy * 0.5f * DEG2RAD) / most, false}; }
PatchView patchViewShadow(float texel, float most) { return {1 / (texel * most), true}; }

float patchError(const PatchView& v, const float ball[4], float error, Vector3 eye, float size) {
  if (v.flat) return error * size * v.scale;
  const float d = Vector3Distance(Vector3Scale({ball[0], ball[1], ball[2]}, size), eye) - ball[3] * size;
  return error * size * v.scale / std::max(d, kPatchNear);
}

bool patchDrawn(const PatchView& v, const Patch& p, Vector3 eye, float size) {
  return patchError(v, p.self, p.selfError, eye, size) <= 1 && patchError(v, p.coarser, p.coarserError, eye, size) > 1;
}

int patchesWanted(const PatchView& v, const std::vector<Patch>& patches, float reach, float distance, float size) {
  const float d = v.flat ? 1 : std::max(distance - reach * size, kPatchNear);
  const float least = d / (v.scale * size) * 0.999f;
  const auto it = std::partition_point(patches.begin(), patches.end(), [&](const Patch& p) { return p.coarserError > least; });
  return int(it - patches.begin());
}

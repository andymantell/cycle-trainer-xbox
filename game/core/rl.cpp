#include "rl.h"

#include <atomic>
#include <cstdlib>

namespace {
std::atomic<unsigned int> nextHeadless{1};
unsigned int headlessUpload(const Mesh&) { return nextHeadless++; }
void headlessUnload(unsigned int) {}
unsigned int headlessReserve(int) { return nextHeadless++; }
void headlessAppend(unsigned int, const Mesh&, int) {}
unsigned int headlessMorph(const Mesh*, int, const uint32_t*, int) { return nextHeadless++; }
const MeshBackend kHeadless{headlessUpload, headlessUnload, headlessReserve, headlessAppend, nullptr, nullptr, headlessMorph, nullptr};
const MeshBackend* backend = &kHeadless;
}  // namespace

void setMeshBackend(const MeshBackend* b) { backend = b ? b : &kHeadless; }
bool SettleMeshes(bool wait) { return backend->settle ? backend->settle(wait) : true; }
void WantGround(const int* layers, int count) {
  if (backend->ground) backend->ground(layers, count);
}

void FreeUnloadedMeshes() {
  if (backend->flush) backend->flush();
}

void* MemAlloc(unsigned int size) { return std::calloc(size, 1); }
void MemFree(void* p) { std::free(p); }

namespace {
thread_local UploadStats tUploads;
}

void UploadMesh(Mesh* mesh, bool) {
  if (mesh && !mesh->gpu && mesh->vertexCount > 0) {
    mesh->gpu = backend->upload(*mesh);
    tUploads.count++;
    tUploads.verts += mesh->vertexCount;
  }
}

Mesh UploadMorph(const Mesh* frames, int count, const uint32_t* corner, int corners) {
  Mesh m{};
  if (!frames || count <= 0 || frames[0].vertexCount <= 0 || !backend->uploadMorph) return m;
  for (int i = 1; i < count; i++)
    if (frames[i].vertexCount != frames[0].vertexCount) return m;
  m.gpu = backend->uploadMorph(frames, count, corner, corners);
  if (!m.gpu) return m;
  m.vertexCount = frames[0].vertexCount, m.triangleCount = corner ? corners / 3 : frames[0].triangleCount;
  tUploads.count++;
  tUploads.verts += m.vertexCount * count;
  return m;
}

Mesh UploadPatches(const Mesh& vertices, const PatchModel& model) {
  Mesh m{};
  if (vertices.vertexCount <= 0 || !backend->uploadPatches) return m;
  m.gpu = backend->uploadPatches(vertices, model);
  if (!m.gpu) return m;
  m.vertexCount = vertices.vertexCount;
  tUploads.count++;
  tUploads.verts += m.vertexCount;
  return m;
}

void ReserveMesh(Mesh* mesh, int capacity) {
  if (!mesh || mesh->gpu || capacity <= 0 || !backend->reserve) return;
  mesh->gpu = backend->reserve(capacity);
  mesh->capacity = mesh->gpu ? capacity : 0;
  mesh->vertexCount = mesh->triangleCount = 0;
}

bool AppendMesh(Mesh* mesh, const Mesh& part) {
  if (!mesh || !mesh->gpu || !mesh->capacity) return false;
  if (part.vertexCount <= 0) return true;
  if (mesh->vertexCount + part.vertexCount > mesh->capacity) return false;
  backend->append(mesh->gpu, part, mesh->vertexCount);
  mesh->vertexCount += part.vertexCount;
  mesh->triangleCount = mesh->vertexCount / 3;
  return true;
}

void noteUploadParts(float packMs, float bufferMs) {
  tUploads.packMs += packMs;
  tUploads.bufferMs += bufferMs;
}

UploadStats takeUploadStats() {
  UploadStats s = tUploads;
  tUploads = {};
  return s;
}

void UnloadMesh(Mesh mesh) {
  if (mesh.gpu) backend->unload(mesh.gpu);
  std::free(mesh.vertices);
  std::free(mesh.normals);
  std::free(mesh.colors);
  std::free(mesh.materials);
  std::free(mesh.texcoords);
}

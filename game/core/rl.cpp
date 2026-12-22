#include "rl.h"

#include <atomic>
#include <cstdlib>

namespace {
std::atomic<unsigned int> nextHeadless{1};
unsigned int headlessUpload(const Mesh&) { return nextHeadless++; }
void headlessUnload(unsigned int) {}
unsigned int headlessReserve(int) { return nextHeadless++; }
void headlessAppend(unsigned int, const Mesh&, int) {}
const MeshBackend kHeadless{headlessUpload, headlessUnload, headlessReserve, headlessAppend};
const MeshBackend* backend = &kHeadless;
}  // namespace

void setMeshBackend(const MeshBackend* b) { backend = b ? b : &kHeadless; }
bool SettleMeshes(bool wait) { return backend->settle ? backend->settle(wait) : true; }

void FreeUnloadedMeshes() {
  if (backend->flush) backend->flush();
}

void MakeRoomForMeshes() {
  if (backend->makeRoom) backend->makeRoom();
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

#include "rl.h"

#include <atomic>
#include <cstdlib>

namespace {
std::atomic<unsigned int> nextHeadless{1};
unsigned int headlessUpload(const Mesh&) { return nextHeadless++; }
void headlessUnload(unsigned int) {}
const MeshBackend kHeadless{headlessUpload, headlessUnload};
const MeshBackend* backend = &kHeadless;
}  // namespace

void setMeshBackend(const MeshBackend* b) { backend = b ? b : &kHeadless; }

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

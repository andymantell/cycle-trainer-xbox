// The few raylib types the game logic was written against, without raylib.
//
// cycle-trainer built on raylib; the Xbox game doesn't. The vector and
// matrix maths is raylib's own raymath.h (zlib licence, vendored in
// third_party/raymath), which stands alone. The rest is declared here with
// the same names and layouts, so the copied code reads as it did:
//   - Color, Rectangle, BoundingBox, Camera3D: plain data.
//   - Mesh: the CPU-side arrays the world builders fill, plus a handle
//     (`gpu`) the renderer sets when it uploads the mesh. 0 means "not on
//     the GPU". UploadMesh and UnloadMesh go through a MeshBackend that the
//     renderer installs; with none installed (tests, tools) a mesh gets a
//     made-up handle and nothing is drawn.
#pragma once
#include <cstdint>
#include "raymath.h"


#ifndef PI
#define PI 3.14159265358979323846f
#endif
#ifndef DEG2RAD
#define DEG2RAD (PI / 180.0f)
#endif
#ifndef RAD2DEG
#define RAD2DEG (180.0f / PI)
#endif

struct Color {
  unsigned char r, g, b, a;
};

struct Rectangle {
  float x, y, width, height;
};

struct BoundingBox {
  Vector3 min, max;
};

// raylib's CAMERA_PERSPECTIVE and CAMERA_ORTHOGRAPHIC.
enum CameraProjection { CAMERA_PERSPECTIVE = 0, CAMERA_ORTHOGRAPHIC = 1 };

struct Camera3D {
  Vector3 position;
  Vector3 target;
  Vector3 up;
  float fovy;      // degrees, vertical; the near plane's width when orthographic
  int projection;  // CameraProjection
};
using Camera = Camera3D;

#define WHITE Color{255, 255, 255, 255}

// Triangles with a position and colour per vertex and maybe a normal; no
// indices (the game draws triangle soups). Arrays are malloc'd and owned
// by the mesh until UnloadMesh.
struct Mesh {
  int vertexCount = 0;
  int triangleCount = 0;
  float* vertices = nullptr;       // 3 per vertex
  float* normals = nullptr;        // 3 per vertex, or null for flat shading
  unsigned char* colors = nullptr; // 4 per vertex (RGBA)
  unsigned char* materials = nullptr;  // 1 per vertex (core/material.h), or null for none
  unsigned short* blends = nullptr;    // 1 per vertex (Soup::blend), or null for none
  float* texcoords = nullptr;      // 2 per vertex, or null (only the textured plants have them)
  unsigned int gpu = 0;            // the renderer's handle; 0 when not uploaded
  int capacity = 0;                // a growing mesh's room (ReserveMesh), else 0
  // false: every vertex kept as given, none welded into one with its twin.
  // An instance stream's: read by instance number, not through indices, so
  // a welded twin shifted every instance after it (the dry-stone walls'
  // stones, drawn as other stones or as nothing).
  bool weld = true;
  // false: `materials` holds other bytes (the grass sward's blade slopes, an
  // instance stream's data), not core/material.h's: no plant atlas wanted.
  bool materialBytes = true;
};

struct PatchModel;  // patches.h

// What the renderer does with meshes. upload() returns a nonzero handle.
struct MeshBackend {
  unsigned int (*upload)(const Mesh& mesh) = nullptr;
  void (*unload)(unsigned int handle) = nullptr;
  // A growing mesh (ReserveMesh, AppendMesh): room for `capacity` vertices
  // made up front, then vertices written in place after those already there.
  unsigned int (*reserve)(int capacity) = nullptr;
  void (*append)(unsigned int handle, const Mesh& part, int at) = nullptr;
  // Give back now what unload() let go of (FreeUnloadedMeshes).
  void (*flush)() = nullptr;
  // Whether what the meshes sent so far need before they can be drawn as
  // they should is in (the renderer's plant atlases they use, read in on
  // threads of their own); with wait, waits for it. Or nullptr (always in).
  bool (*settle)(bool wait) = nullptr;
  // A set of poses (UploadMorph).
  unsigned int (*uploadMorph)(const Mesh* frames, int count, const uint32_t* corner, int corners) = nullptr;
  // A model in patches (UploadPatches).
  unsigned int (*uploadPatches)(const Mesh& vertices, const PatchModel& model) = nullptr;
  // The photo materials (layers of core/material.h's library) the stage about
  // to go up lays its ground with (WantGround): read in with it, by settle().
  // Or nullptr (all of them always in).
  void (*ground)(const int* layers, int count) = nullptr;
};
// Installs the renderer's backend (nullptr: back to the headless one).
void setMeshBackend(const MeshBackend* backend);

// Unloaded meshes' memory given back now, waiting for the GPU to finish with it: between scenes, before the next is
// built. (Otherwise it goes once a later frame has been drawn: nothing is freed while a load draws none.) Not while a
// frame is being recorded.
void FreeUnloadedMeshes();

void* MemAlloc(unsigned int size);  // zeroed
void MemFree(void* p);
// Sends the mesh to the GPU and sets mesh->gpu. `dynamic` is ignored.
void UploadMesh(Mesh* mesh, bool dynamic);
// The poses of one animal, `count` meshes with the same corners in the same
// order (only where they are and which way they face differ), as one mesh on
// the GPU: every pose's vertices, one set of indices. Drawn as a mix
// of them (SceneSink::drawMorph), not by draw(). The mesh returned has no
// CPU arrays, and its counts are one pose's; gpu 0 if they don't match.
// corner (or nullptr: every three vertices a triangle, twins welded): the
// triangles' corners, `corners` of them, for vertices kept as given (a mesh
// laid while the game is drawn: no time spent welding, and its room from the
// renderer's arena, as ReserveMesh's).
Mesh UploadMorph(const Mesh* frames, int count, const uint32_t* corner = nullptr, int corners = 0);
// A model in patches (patches.h): its vertices, and the model whose indices
// and patches go with them, which must stay. Drawn by SceneSink::drawPatches,
// not by draw(). The mesh returned has no CPU arrays; gpu 0 where the
// renderer can't.
Mesh UploadPatches(const Mesh& vertices, const PatchModel& model);
// Frees the GPU copy (if any) and the CPU arrays.
void UnloadMesh(Mesh mesh);
// Whether what the meshes sent so far need before they draw is in (MeshBackend::settle);
// with wait (the default), waits for it.
bool SettleMeshes(bool wait = true);
// The ground photos the stage about to be uploaded uses (groundLayers), in once SettleMeshes says so.
void WantGround(const int* layers, int count);
// A mesh that grows where it is on the GPU, for what is laid a little at a
// time while the game is drawn (the tyre tracks): room for `capacity`
// vertices, none yet (mesh->vertexCount 0). Frames already sent on still
// draw the vertices they were given, which never change, so nothing is made
// again or re-sent: only the new vertices go up. The room comes from memory
// the renderer set aside at the start, so no GPU buffer is made either
// (making one on the Xbox waited up to 50 ms behind the next stage's
// building: the 422b9d7 tour's stalls). Freed with UnloadMesh.
void ReserveMesh(Mesh* mesh, int capacity);
// Adds part's vertices after the mesh's (none past its capacity: false).
bool AppendMesh(Mesh* mesh, const Mesh& part);

// What this thread's uploads cost since it last asked (the performance
// report's, per frame): how many, the vertices, the time packing and
// welding them, and the time making and filling the GPU buffer. The
// backend notes its own parts; UploadMesh the count and vertices.
struct UploadStats {
  int count = 0;
  long verts = 0;
  float packMs = 0, bufferMs = 0;
};
void noteUploadParts(float packMs, float bufferMs);
UploadStats takeUploadStats();

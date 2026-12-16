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
  // false: every vertex kept as given, none welded into one with its twin.
  // An instance stream's: read by instance number, not through indices, so
  // a welded twin shifted every instance after it (the dry-stone walls'
  // stones, drawn as other stones or as nothing).
  bool weld = true;
};

// What the renderer does with meshes. upload() returns a nonzero handle.
struct MeshBackend {
  unsigned int (*upload)(const Mesh& mesh) = nullptr;
  void (*unload)(unsigned int handle) = nullptr;
};
// Installs the renderer's backend (nullptr: back to the headless one).
void setMeshBackend(const MeshBackend* backend);

void* MemAlloc(unsigned int size);  // zeroed
void MemFree(void* p);
// Sends the mesh to the GPU and sets mesh->gpu. `dynamic` is ignored.
void UploadMesh(Mesh* mesh, bool dynamic);
// Frees the GPU copy (if any) and the CPU arrays.
void UnloadMesh(Mesh mesh);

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

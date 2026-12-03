// The photo materials the land and its rocks are textured with. Each is a
// layer of the renderer's texture arrays, built by tools/materials.py from
// game/assets/materials/materials.json (the same order: layer = id - 1).
// A vertex's material picks its texture; its colour still sets the hue,
// so the biomes' palettes carry on, with the photo's detail on top.
#pragma once
#include <cstdint>

#include "course.h"

enum class Material : uint8_t { None, Rock, Sand, Ground, Grass, Dirt, Asphalt, Snow };
constexpr int kMaterialLayers = 7;  // every Material but None

inline uint8_t mat(Material m) { return uint8_t(m); }

// How many metres each material's texture spans before it repeats, in
// layer order (Rock first): what the photos were taken of.
constexpr float kMaterialTile[kMaterialLayers] = {12.0f, 4.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f};

// What the open ground of a biome is, where it isn't rock, snow or shore.
inline Material groundMaterial(BiomeId b) {
  switch (b) {
    case BiomeId::Canyon:
    case BiomeId::Dunes: return Material::Sand;
    case BiomeId::Savanna:
    case BiomeId::Volcano:
    case BiomeId::Provence: return Material::Ground;
    case BiomeId::Winter: return Material::Snow;
    case BiomeId::Neon: return Material::Asphalt;
    default: return Material::Grass;
  }
}

// Whether a model from assets/models is a rock (textured as one).
inline bool isRockPart(const char* name) {
  for (const char* p = name; *p; p++)
    if (p[0] == 'r' && p[1] == 'o' && p[2] == 'c' && p[3] == 'k') return true;
  return name[0] == 'k' && name[1] == 'o' && name[2] == 'p';  // kopje
}

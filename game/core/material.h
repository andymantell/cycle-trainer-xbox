// The photo materials the land and its rocks are textured with. Each is a
// layer of the renderer's texture arrays, built by tools/materials.py from
// game/assets/materials/materials.json (the same order: layer = id - 1).
// A vertex's material picks its texture; its colour still sets the hue,
// so the biomes' palettes carry on, with the photo's detail on top.
#pragma once
#include <cstdint>
#include <cstring>

#include "course.h"

enum class Material : uint8_t { None, Rock, Sand, Ground, Grass, Dirt, Asphalt, Snow };
constexpr int kMaterialLayers = 7;  // every Material but None

inline uint8_t mat(Material m) { return uint8_t(m); }

// How many metres each material's texture spans before it repeats, in
// layer order (Rock first): what the photos were taken of.
constexpr float kMaterialTile[kMaterialLayers] = {12.0f, 4.0f, 3.0f, 3.0f, 3.0f, 4.0f, 4.0f};

// The textured models (assets/models: the plants made by tools/plants, the
// rider and bike by tools/rider), "plants" for short: a vertex
// material from kPlantMaterial on is a layer of the plant arrays instead,
// sampled by the model's own texture coordinates with an alpha cut-out.
// A model's glTF material is named "plant:<atlas>"; the atlases are in
// this order in game/assets/plants/plants.json (tools/materials.py).
constexpr uint8_t kPlantMaterial = 8;
constexpr const char* kPlantAtlases[] = {"cactus", "scrub", "drygrass", "rider", "bike", "pine", "flowers", "bush", "grass", "fern",
                                               "juniper", "pinyon", "sage", "yucca", "rabbitbrush", "broadleaf", "birch", "birchgreen", "autumn", "wayside",
                                               "chalet", "adobe", "cabin", "cottage", "sakura", "heather", "med", "japan", "masonry", "timber", "tropic", "savanna", "jungle", "waterside",
                                               "snowpine", "hedge", "meadow", "provence", "rondavel", "rainforest", "coast", "cornish", "cattle", "sheep",
                                               "deer", "safari", "camel", "bushland"};
constexpr int kPlantLayers = int(sizeof kPlantAtlases / sizeof kPlantAtlases[0]);
inline int plantAtlas(const char* name) {
  for (int i = 0; i < kPlantLayers; i++)
    if (std::strcmp(name, kPlantAtlases[i]) == 0) return i;
  return -1;
}
// A far-off tree's impostor (core/meshes.h appendImpostor): a square the
// vertex shader turns to face the camera, showing baked pictures of the tree.
constexpr uint8_t kImpostorMaterial = 250;
// A vertex's material with this bit set casts no shadow (depth_vs drops it):
// the Rainforest's floor plants, in the canopy's shade already, whose leaf
// cards only cost the shadow maps. Every other use takes plainMaterial.
constexpr uint8_t kNoShadowBit = 0x80;
inline uint8_t plainMaterial(uint8_t m) { return m == kImpostorMaterial ? m : uint8_t(m & ~kNoShadowBit); }
inline bool isPlantMaterial(uint8_t m) { m = plainMaterial(m); return m >= kPlantMaterial && m != kImpostorMaterial; }

// What the open ground of a biome is, where it isn't rock, snow or shore.
inline Material groundMaterial(BiomeId b) {
  switch (b) {
    case BiomeId::Dunes: return Material::Sand;
    case BiomeId::Canyon:  // (stony desert soil: ripples only in the drifts, see terrain.cpp)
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
  if (name[0] == 'h' && name[1] == 'o' && name[2] == 'o') return true;  // hoodoo
  return name[0] == 'k' && name[1] == 'o' && name[2] == 'p';  // kopje
}

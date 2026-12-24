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

// The photo-scanned library (game/assets/materials/materials.json, the
// same order): a layer each of the renderer's arrays. The first seven are
// the Material slots' own (layer = id - 1); the rest are what the biomes
// put in those slots instead (groundLook). tile: how many metres the photo
// spans before it repeats. For everything lying on the ground that is the
// size of the real patch that was scanned (Poly Haven's `dimensions`), so
// a leaf, a pebble or a blade of grass comes out life size: stretched to
// two or three times that, as they were until 2026-12-23, the ground by
// the trail looked smeared and its litter like cobbles. (The cliffs' rock
// is stretched on purpose: seen from far off, and few of them.)
struct MaterialLayer {
  const char* name;
  float tile;
};
constexpr MaterialLayer kMaterialLibrary[] = {
    {"rock", 12.0f}, {"sand", 4.0f}, {"ground", 4.0f}, {"grass", 2.0f}, {"dirt", 2.07f},
    {"asphalt", 3.0f}, {"snow", 4.0f}, {"mossy_litter", 3.0f}, {"tyre_mud", 2.25f}, {"leafy_mud", 1.3f},
    {"mossy_rock", 6.0f}, {"limestone", 7.0f}, {"granite", 5.0f}, {"stony_trail", 2.0f}, {"needles", 3.15f},
    {"laterite", 2.0f}, {"beach", 3.0f}, {"sea_rock", 5.0f}, {"dry_grass", 2.0f},
    {"stony_path", 2.17f},
    // The trees' bark at full size (tools/plants/bark_strips.py, core/bark.h; tile unused).
    {"bark_oak", 1.0f}, {"bark_hawthorn", 1.0f}, {"bark_maple", 1.0f}, {"bark_pine", 1.0f}, {"bark_cedar", 1.0f},
    {"bark_sakura", 1.0f}, {"bark_beech", 1.0f}, {"bark_hornbeam", 1.0f},
    {"bark_sycamore", 1.0f}, {"bark_rough", 1.0f}, {"bark_fever", 1.0f}, {"bark_redwood", 1.0f}, {"bark_stringy", 1.0f},
    {"bark_palm", 1.0f},
    // Woodland floors laid over the land under the canopy (GroundLook floorA, floorB; world_ps forestFloor).
    {"autumn_leaves", 2.3f}, {"leaf_litter", 1.5f}, {"woodland_floor", 2.0f}, {"pine_litter", 2.0f}, {"pine_sand", 2.0f},
    // Turf seen up close (groundLook's Grass slot): moss over needles, and grass with fallen leaves in it.
    {"moss_needles", 2.0f}, {"leafy_grass", 2.0f}};
constexpr int kMaterialLibraryLayers = int(sizeof kMaterialLibrary / sizeof kMaterialLibrary[0]);
inline int materialLayer(const char* name) {
  for (int i = 0; i < kMaterialLibraryLayers; i++)
    if (std::strcmp(name, kMaterialLibrary[i].name) == 0) return i;
  return -1;
}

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
                                               "deer", "safari", "camel", "bushland", "spring", "woodfloor", "rider2", "bike2",
                                               "lapland", "lapgear", "reindeer", "rotorua", "woodgeo", "birds", "birds2", "mammals", "mammals2", "companions", "schoorl", "drystone",
                                               "oak", "beech", "hornbeam", "maple", "silverbirch",
                                               "oakau", "beechau", "hornbeamau", "mapleau", "silverbirchau",
                                               "sequoia", "radiata", "kunzea",
                                               "spruce", "larch", "arolla",
                                               "downybirch", "nordpine", "rowan",
                                               "gavilan", "virola", "ceiba", "almendro",
                                               "snowspruce", "snowscots", "mtnbirch",
                                               "cottage_spring", "cottage_white",
                                               "croft", "fjordhouse_0", "fjordhouse_1", "fjordhouse_2", "farmhouse", "mas_0", "mas_1", "minka_0", "minka_1",
                                               "villa", "dunehouse", "seaside", "shrine", "longhouse",
                                               "corsican",
                                               "yoshino", "sugi",
                                               "olivetree", "ccypress", "umbrella",
                                               "tortilis", "yfever",
                                               "osteo", "edulis",
                                               "thorn", "woodfloor2", "alpinegeo", "moorgeo", "fjordgeo", "meadowgeo", "canyongeo", "medgeo", "sakurageo", "rforestgeo",
                                               "trailprops", "shrubsa", "shrubsb", "azaleas", "farmprops", "savannageo", "wintergeo", "rotoruageo", "dunesgeo", "roadside", "churches", "ruins", "rforestbig", "tykky", "deadwood", "deadwood2", "deadwood3", "torii"};
constexpr int kPlantLayers = int(sizeof kPlantAtlases / sizeof kPlantAtlases[0]);
inline int plantAtlas(const char* name) {
  for (int i = 0; i < kPlantLayers; i++)
    if (std::strcmp(name, kPlantAtlases[i]) == 0) return i;
  return -1;
}
// A far-off tree's impostor (core/meshes.h appendImpostor): a square the
// vertex shader turns to face the camera, showing baked pictures of the tree.
constexpr uint8_t kImpostorMaterial = 250;
inline bool isPlantMaterial(uint8_t m) { return m >= kPlantMaterial && m != kImpostorMaterial; }
static_assert(kPlantMaterial + kPlantLayers <= kImpostorMaterial, "the plant atlases run into the impostor material (a vertex material is a byte)");

// Whether a model is dead wood as it was scanned (tools/plants/build_deadwood.py): a fallen
// trunk, an old stump or roots, lying on the land and drawn in levels as the boulders are.
inline bool isWoodScan(const char* name) { return std::strncmp(name, "fallen_", 7) == 0 || std::strncmp(name, "oldstump_", 9) == 0 || std::strncmp(name, "trailroots_", 11) == 0; }

// What the open ground of a biome is, where it isn't rock, snow or shore.
inline Material groundMaterial(BiomeId b) {
  switch (b) {
    case BiomeId::Canyon:  // (stony desert soil: ripples only in the drifts, see terrain.cpp)
    case BiomeId::Savanna:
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

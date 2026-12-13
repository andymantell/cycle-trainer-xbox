// The relief of the land's photo materials (world_ps relief.hlsli): per
// layer of kMaterialLibrary, how deep its bumps stand (metres, from its
// height map's lowest to its highest), and where in 0..1 that map's lowest
// and highest are. The maps are Poly Haven's displacement, each with its
// own range (dirt_floor spans 0.36..0.62, lichen_rock 0.17..0.90), so
// they're stretched to 0..1 before the depth is laid on: lo and hi are the
// 1st and 99th percentiles of each 1k map (measured 2026-12-13). The
// depths are by eye from the scans' own subjects (a few centimetres of
// stones in a path, a hand's depth of fissures in a cliff); Poly Haven
// gives none.
#pragma once
#include <cstring>

struct ReliefLayer {
  const char* name;  // kMaterialLibrary's
  float lo, hi;      // the height map's 1st and 99th percentiles
  float depth;       // metres, lo to hi
};
constexpr ReliefLayer kReliefLayers[] = {
    {"rock", 0.36f, 0.85f, 0.10f},        // cliff_side: fissured cliff (12 m tile)
    {"sand", 0.22f, 0.80f, 0.012f},       // aerial_sand: ripples
    {"ground", 0.18f, 0.56f, 0.045f},     // dry_ground_rocks: stones in dry earth
    {"grass", 0.18f, 0.66f, 0.03f},       // grass_path_2: short turf
    {"dirt", 0.36f, 0.62f, 0.03f},        // dirt_floor: trodden earth, crumbs
    {"asphalt", 0.36f, 0.84f, 0.006f},    // asphalt_02: aggregate
    {"snow", 0.23f, 0.84f, 0.03f},        // snow_02: trodden snow
    {"mossy_litter", 0.18f, 0.75f, 0.035f},  // forest_leaves_02: leaf litter
    {"tyre_mud", 0.14f, 0.54f, 0.06f},    // muddy_tracks: tyre ruts in mud
    {"leafy_mud", 0.14f, 0.45f, 0.04f},   // brown_mud_leaves_01
    {"mossy_rock", 0.20f, 0.94f, 0.06f},  // mossy_rock
    {"limestone", 0.25f, 0.84f, 0.08f},   // rock_face_03
    {"granite", 0.17f, 0.90f, 0.06f},     // lichen_rock
    {"stony_trail", 0.48f, 0.80f, 0.06f}, // rocky_trail: stones in a path
    {"needles", 0.32f, 0.50f, 0.025f},    // forest_ground_04: needles and cones
    {"laterite", 0.15f, 0.50f, 0.04f},    // red_laterite_soil_stones
    {"beach", 0.49f, 0.87f, 0.015f},      // coast_sand_03
    {"sea_rock", 0.58f, 0.69f, 0.05f},    // seaside_rock
    {"dry_grass", 0.22f, 0.54f, 0.03f},   // withered_grass
    {"basalt", 0.38f, 0.92f, 0.08f},      // dark_rock
    {"stony_path", 0.42f, 0.73f, 0.05f},  // stony_dirt_path
};
constexpr int kReliefLayerCount = int(sizeof kReliefLayers / sizeof kReliefLayers[0]);
inline const ReliefLayer* reliefOf(const char* name) {
  for (const ReliefLayer& r : kReliefLayers)
    if (std::strcmp(r.name, name) == 0) return &r;
  return nullptr;
}

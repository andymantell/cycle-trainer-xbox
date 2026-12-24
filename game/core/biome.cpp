#include "biome.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "grass.h"
#include "material.h"
#include "noise.h"
#include "place.h"

namespace {

Color hex(unsigned v) { return {(unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v, 255}; }

Biome alpine() {
  Biome b{};
  b.id = BiomeId::Alpine, b.name = "Alpine", b.key = "alpine";
  b.trailDirt = hex(0x7e6c56), b.trailWorn = hex(0xaa9c86);  // (limestone grit and brown soil, not red clay)
  b.grassA = hex(0x8fae5c), b.grassB = hex(0x72984d), b.grassDark = hex(0x587944), b.meadow = hex(0xa5ba68);
  b.turf = hex(0x8fa860), b.rockA = hex(0x9a958c), b.rockB = hex(0x857f77), b.snow = hex(0xf2f5f7);
  b.sand = hex(0xd8c79a), b.verge = hex(0xc9b48f);
  b.strata[0] = hex(0xb08a63), b.strata[1] = hex(0x96714f), b.strata[2] = hex(0xc4a27a), b.strata[3] = hex(0x8a6a50);
  b.waterTop = hex(0x5fb0d8);
  b.trees = {"pine", 3}, b.highTrees = {"pine", 3};
  b.rocks = {"rock", 5}, b.cover = {"flowers", 2}, b.house = {"chalet", 0}, b.animal = {"cow", 4};
  b.light = Light{};
  return b;
}

Biome autumn() {
  Biome b = alpine();
  b.id = BiomeId::Autumn, b.name = "Autumn woods", b.key = "autumn";
  b.trailDirt = hex(0x5e4630), b.trailWorn = hex(0x7e6448);  // (dark leaf-mould soil, packed paler)
  b.grassA = hex(0x9aa457), b.grassB = hex(0x7d8c45), b.grassDark = hex(0x6b6a3a), b.meadow = hex(0xc29a4a);
  b.turf = hex(0xb07a3e), b.verge = hex(0xa8865a);
  b.relief = 0.8f, b.mountains = 0.45f, b.lakes = 0.8f;
  b.snowLine = 400, b.treeLine = 250;
  b.trees = {"autumn", 4}, b.highTrees = {"birch", 2}, b.forest = 0.85f;
  b.cover = {"toadstool", 0}, b.house = {"cottage", 0}, b.animal = {"deer", 4}, b.animalScale = 1.0f;
  b.light.sunDir = {-0.6f, 0.5f, -0.6f};
  b.light.sunColor = {1.6f, 1.2f, 0.85f};
  b.light.skyColor = {0.45f, 0.48f, 0.58f};
  b.light.groundColor = {0.34f, 0.24f, 0.15f};
  b.light.skyTop = {132, 160, 200, 255}, b.light.skyHorizon = {240, 222, 196, 255};
  return b;
}

Biome canyon() {
  Biome b = alpine();
  b.id = BiomeId::Canyon, b.name = "Red rock canyon", b.key = "canyon";
  b.grassA = hex(0xc98a58), b.grassB = hex(0xb9764a), b.grassDark = hex(0xa5603c), b.meadow = hex(0xd9a66e);
  b.turf = hex(0xc28552), b.rockA = hex(0xb4583a), b.rockB = hex(0x9c4a30), b.sand = hex(0xe2c08c);
  b.verge = hex(0xd8aa78), b.snow = hex(0xf0e2cc);
  b.strata[0] = hex(0xc8683e), b.strata[1] = hex(0xe0a06a), b.strata[2] = hex(0xb0502f), b.strata[3] = hex(0xd88a56);
  b.waterTop = hex(0x4fb3b0);
  b.relief = 1.2f, b.mountains = 1.1f, b.lakes = 0, b.terraces = true, b.usRoad = true;
  b.snowLine = 2000, b.treeLine = 400;
  // The Colorado Plateau: pinyon-juniper woodland, sagebrush between.
  b.trees = {"juniper", 3}, b.highTrees = {"pinyon", 2}, b.forest = 0.3f;
  b.rocks = {"redrock", 3}, b.cover = {"sage", 3}, b.house = {"adobe", 0}, b.animal = {};
  b.clouds = 5;
  b.trailDirt = hex(0xa85c38), b.trailWorn = hex(0xd08a5a);
  b.light.sunDir = {-0.5f, 0.7f, -0.5f};
  b.light.sunColor = {1.75f, 1.42f, 1.05f};
  b.light.skyColor = {0.42f, 0.55f, 0.74f};
  b.light.groundColor = {0.42f, 0.26f, 0.16f};
  b.light.skyTop = {84, 150, 220, 255}, b.light.skyHorizon = {246, 220, 186, 255};
  b.light.varnish = 1;
  return b;
}

Biome winter() {
  Biome b = alpine();
  b.id = BiomeId::Winter, b.name = "Winter", b.key = "winter";
  b.grassA = hex(0xeef3f7), b.grassB = hex(0xdfe8f0), b.grassDark = hex(0xc9d6e2), b.meadow = hex(0xf6f8fa);
  b.turf = hex(0xe6edf3), b.rockA = hex(0x7d7f86), b.rockB = hex(0x6a6c73), b.snow = hex(0xffffff);
  b.sand = hex(0xd5dde4), b.verge = hex(0xb8b2a8);
  b.waterTop = hex(0xbfe0ee);
  // Finnish Lapland in late winter (Andy's choice, 2026-12-08; after photos
  // of Ylläs, Levi, Pallas and Riisitunturi): the winter fat-bike trails,
  // groomed by snowmobile, through narrow snow-laden spruce and Scots pine,
  // over open frozen bog and up onto low rounded fells, whose tops are bare
  // or stand in crown-snow-loaded "tykky" spruces; reindeer, lean-tos.
  b.snowy = true, b.frozen = true, b.snowLine = -2000;
  b.relief = 0.8f, b.mountains = 0.6f, b.lakes = 1.1f, b.fells = true;
  b.treeLine = -25;  // (the fells rise bare above the forest)
  // A groomed winter trail is packed snow, not earth: a little greyer and
  // flatter than the soft snow either side of it.
  b.trailDirt = hex(0xc4ccd6), b.trailWorn = hex(0xd8dee6);
  b.trees = {"lapspruce", 3}, b.highTrees = {"tykky", 3}, b.forest = 0.9f;
  b.cover = {"twigs", 2}, b.house = {"cabin", 0}, b.animal = {"reindeer", 4}, b.animalScale = 1.0f;
  // A low March sun (at 67-68 N it gets no higher than about 20-25 degrees
  // then), warm on the snow, the shade blue.
  b.light.sunDir = {-0.66f, 0.34f, -0.62f};
  b.light.sunColor = {1.5f, 1.24f, 1.04f};
  b.light.skyColor = {0.46f, 0.56f, 0.78f};
  b.light.groundColor = {0.44f, 0.45f, 0.5f};
  b.light.skyTop = {112, 152, 208, 255}, b.light.skyHorizon = {238, 226, 228, 255};
  return b;
}

Biome coast() {
  Biome b = alpine();
  b.id = BiomeId::Coast, b.name = "Coast", b.key = "coast";
  b.trailDirt = hex(0x766a5a), b.trailWorn = hex(0xa09684);  // (slate and granite grit)
  // A British seaside (Andy's choice, 2026-12-06; after photos of St Ives,
  // Weston and Sandown): fresh green turf, golden sand, grey granite and
  // slate, and a grey-green sea, not a Mediterranean turquoise.
  b.grassA = hex(0x86a052), b.grassB = hex(0x779447), b.grassDark = hex(0x5f7b3f), b.meadow = hex(0x9caf62);
  b.turf = hex(0x93a45e), b.sand = hex(0xe0cc98), b.verge = hex(0xcdbb92);
  b.rockA = hex(0x8f8a80), b.rockB = hex(0x77736b);
  b.waterTop = hex(0x3a8aa4);
  b.relief = 0.75f, b.mountains = 0, b.lakes = 0.4f, b.sea = true;
  b.snowLine = 1000, b.treeLine = 300;
  // Few trees by the sea, bent by the wind: hawthorns on the front, sycamore
  // and beech in the sheltered combes inland.
  b.trees = {"hawthorn", 2}, b.highTrees = {"tree", 3}, b.forest = 0.22f;
  b.cover = {"marram", 0}, b.house = {"cottage", 0}, b.animal = {"sheep", 3}, b.animalScale = 1.0f;
  b.clouds = 12;
  b.light.sunColor = {1.6f, 1.45f, 1.2f};
  b.light.skyColor = {0.4f, 0.56f, 0.76f};
  b.light.groundColor = {0.32f, 0.3f, 0.24f};
  b.light.skyTop = {80, 160, 230, 255}, b.light.skyHorizon = {214, 236, 246, 255};
  return b;
}

Biome tuscany() {
  Biome b = alpine();
  b.id = BiomeId::Tuscany, b.name = "Tuscan hills", b.key = "tuscany";
  b.trailDirt = hex(0xa89c84), b.trailWorn = hex(0xd2cab6);  // (white limestone gravel: the strade bianche)
  b.grassA = hex(0xa9b862), b.grassB = hex(0x93a656), b.grassDark = hex(0x7d8e4a), b.meadow = hex(0xc8c072);
  b.turf = hex(0xb9b06a), b.verge = hex(0xd9c49a), b.rockA = hex(0xc2b29a), b.rockB = hex(0xa89880);
  b.strata[0] = hex(0xc9a47a), b.strata[1] = hex(0xb58c62), b.strata[2] = hex(0xd8b88c), b.strata[3] = hex(0xa98060);
  b.relief = 0.9f, b.mountains = 0.35f, b.lakes = 0.35f, b.fields = true;
  b.snowLine = 1500, b.treeLine = 500;
  b.trees = {"olive", 2}, b.highTrees = {"cypress", 2}, b.forest = 0.45f;
  b.cover = {"haybale", 2}, b.house = {"farmhouse", 0}, b.animal = {"sheep", 3}, b.animalScale = 1.0f;
  b.clouds = 8;
  b.light.sunDir = {-0.6f, 0.5f, -0.6f};
  b.light.sunColor = {1.75f, 1.38f, 0.95f};
  b.light.skyColor = {0.44f, 0.52f, 0.66f};
  b.light.groundColor = {0.38f, 0.3f, 0.2f};
  b.light.skyTop = {110, 162, 214, 255}, b.light.skyHorizon = {246, 228, 196, 255};
  return b;
}

Biome moor() {
  Biome b = alpine();
  b.id = BiomeId::Moor, b.name = "Highland moor", b.key = "moor";
  b.grassA = hex(0x918f5a), b.grassB = hex(0x7b7d4e), b.grassDark = hex(0x5d6040), b.meadow = hex(0xa0a064);  // moor grass tawny and olive, not a lawn
  b.turf = hex(0x8a7a52), b.verge = hex(0xa89a7c), b.waterTop = hex(0x4f8fb0);
  b.trailDirt = hex(0x7a6a56), b.trailWorn = hex(0xa0937c);  // (granite grit, "growan": grey-brown, pale where it's packed; not red clay)
  b.relief = 1.15f, b.mountains = 0.6f, b.lakes = 1.2f, b.heath = true;
  b.snowLine = 600, b.treeLine = -40;
  b.trees = {"hawthorn", 2}, b.highTrees = {"hawthorn", 2}, b.forest = 0.12f;
  b.cover = {"heather", 2}, b.house = {"croft", 0}, b.animal = {"sheep", 3}, b.animalScale = 1.0f;
  b.clouds = 22;
  b.light.sunDir = {-0.5f, 0.55f, -0.62f};
  b.light.sunColor = {1.35f, 1.25f, 1.1f};
  b.light.skyColor = {0.48f, 0.54f, 0.64f};
  b.light.groundColor = {0.3f, 0.28f, 0.24f};
  b.light.skyTop = {120, 146, 178, 255}, b.light.skyHorizon = {214, 222, 226, 255};
  return b;
}

// The Schoorlse Duinen, North Holland (Andy chose it for the dunes stage,
// 2026-12-09), after reference photos (dunes/reference-photos.jpg) and the
// Natura 2000 site analysis: the Netherlands' highest coastal dunes, old
// lime-poor sand heaped by the westerlies into a jumble of ridges and
// knolls 10-50 m high and long since grown over. Black (Corsican) and
// Scots pine planted on them a century ago stand in woods over a floor of
// rusty needles; in the open, grey dune grassland, crowberry and heather
// heath, thickets of sea buckthorn and creeping willow; and here and there
// the sand is bare and white again where the wind has blown it out, pines
// dead on the edge, their roots laid bare. Small pools in the dune slacks.
// The MTB route is singletrack over pale sand and needles.
Biome dunes() {
  Biome b = alpine();
  b.id = BiomeId::Dunes, b.name = "Schoorl dunes", b.key = "dunes";
  b.grassA = hex(0x9d9b6c), b.grassB = hex(0x8a8a5e), b.grassDark = hex(0x5c5e3e), b.meadow = hex(0xa6a274);
  b.turf = hex(0x8c8762), b.rockA = hex(0xcfc6b0), b.rockB = hex(0xb9ae96), b.sand = hex(0xe4ddca);
  b.verge = hex(0xd6ccb4), b.snow = hex(0xf2eee4);
  b.strata[0] = hex(0xd8cfb8), b.strata[1] = hex(0xc4b9a0), b.strata[2] = hex(0xe0d8c4), b.strata[3] = hex(0xb4a88e);
  b.waterTop = hex(0x3e5e64);  // (a slack's pool: peaty, dark under the sky)
  b.relief = 0.35f, b.mountains = 0, b.lakes = 0.06f, b.dunes = true, b.oasis = 0;
  b.snowLine = 3000, b.treeLine = 900;
  b.trees = {"blackpine", 3}, b.highTrees = {"scotspine", 2}, b.forest = 1.0f;
  b.rocks = {"rock", 3}, b.cover = {"crowberry", 2}, b.house = {"dunehouse", 0}, b.animal = {};
  b.animalScale = 1.0f;
  b.clouds = 18;
  b.trailDirt = hex(0xcdc2a6), b.trailWorn = hex(0xddd4bd);  // (pale lime-poor sand, grey where it's packed)
  b.light.sunDir = {-0.5f, 0.62f, -0.6f};
  b.light.sunColor = {1.55f, 1.45f, 1.28f};
  b.light.skyColor = {0.46f, 0.54f, 0.66f};
  b.light.groundColor = {0.34f, 0.32f, 0.26f};
  b.light.skyTop = {104, 146, 196, 255}, b.light.skyHorizon = {214, 224, 230, 255};
  b.light.haze = 1.25f;
  return b;
}

// Rotorua, New Zealand (Andy chose it for the volcanic stage, 2026-12-08):
// the Whakarewarewa Forest's mountain-bike trails on the edge of the
// Rotorua caldera, after reference photos (volcano-reference-photos.jpg):
// groves of coast redwoods planted in 1901 standing 50-60 m over a floor
// of rusty needles and tree ferns; radiata pine plantation and native
// bush (kanuka, ponga, wheki, mamaku) between them; well-draining volcanic
// soil (aa.co.nz) under the trail, a fine brown pumice loam; bush-clad
// crater hills round blue lakes; and here and there the ground steams:
// grey mud and white sinter, stunted kanuka round its edge (rotoruaGeo).
Biome volcano() {
  Biome b = alpine();
  b.id = BiomeId::Volcano, b.name = "Rotorua redwoods", b.key = "volcano";
  b.grassA = hex(0x5f8a3e), b.grassB = hex(0x4f7a36), b.grassDark = hex(0x3a5e2c), b.meadow = hex(0x76994a);
  b.turf = hex(0x6a8446), b.rockA = hex(0xa39d92), b.rockB = hex(0x8a857c), b.sand = hex(0xc2b49a);  // (pale rhyolite; pumice shores)
  b.verge = hex(0x8a7458), b.snow = hex(0xe8e4de);
  b.waterTop = hex(0x3f8fb8);
  b.relief = 1.1f, b.mountains = 0.45f, b.lakes = 1.3f, b.fells = true;  // (the caldera's hills are rounded domes, bush to the top)
  b.snowLine = 3000, b.treeLine = 900;
  b.trees = {"redwood", 3}, b.highTrees = {"radpine", 2}, b.forest = 1.1f;
  b.rocks = {"rock", 5}, b.cover = {"crownfern", 2}, b.house = {"villa", 0}, b.animal = {};
  b.clouds = 14;
  b.trailDirt = hex(0x6a5038), b.trailWorn = hex(0x8c6e4e);  // (Rotorua's "hero dirt": brown pumice loam)
  b.light.sunDir = {-0.45f, 0.74f, -0.5f};
  b.light.sunColor = {1.7f, 1.52f, 1.25f};
  b.light.skyColor = {0.44f, 0.56f, 0.72f};
  b.light.groundColor = {0.26f, 0.28f, 0.2f};
  b.light.skyTop = {78, 146, 214, 255}, b.light.skyHorizon = {214, 226, 232, 255};
  b.light.haze = 1.2f;
  return b;
}

// Rainforest: steep green country under a thick canopy, giants standing
// through it, ferns to the road's edge, waterfalls down every cliff and
// mist hanging in the valleys.
Biome rainforest() {
  Biome b = alpine();
  b.id = BiomeId::Rainforest, b.name = "Rainforest", b.key = "rainforest";
  b.grassA = hex(0x4f9a46), b.grassB = hex(0x3f873e), b.grassDark = hex(0x2f6c36), b.meadow = hex(0x66ab4c);
  b.turf = hex(0x5a8a48), b.rockA = hex(0x6f7468), b.rockB = hex(0x5a6056), b.sand = hex(0xb9a67c);
  b.verge = hex(0x8a7a5c), b.snow = hex(0xe6eee6);
  b.waterTop = hex(0x4f9f8f);
  b.relief = 1.15f, b.mountains = 0.6f, b.lakes = 0.9f, b.falls = true;
  b.snowLine = 3000, b.treeLine = 900;
  b.trees = {"jungle", 3}, b.highTrees = {"kapok", 2}, b.forest = 1.15f;
  b.rocks = {"mossrock", 3}, b.cover = {"junglefern", 2}, b.house = {"longhouse", 0}, b.animal = {};
  b.clouds = 20;
  b.trailDirt = hex(0x6e442a), b.trailWorn = hex(0x845838);  // (wet red-brown clay, redder and paler than the dark litter round it)
  b.light.sunDir = {-0.45f, 0.72f, -0.52f};
  b.light.sunColor = {1.35f, 1.3f, 1.1f};
  b.light.skyColor = {0.5f, 0.6f, 0.62f};
  b.light.groundColor = {0.2f, 0.3f, 0.2f};
  b.light.skyTop = {120, 168, 196, 255}, b.light.skyHorizon = {222, 234, 226, 255};
  b.light.haze = 2.3f;
  return b;
}

// Savanna: a wide plain of gold grass under a big sky, flat-topped
// acacias dotted across it, granite kopjes, red earth, and herds grazing
// a long way off.
Biome savanna() {
  Biome b = alpine();
  b.id = BiomeId::Savanna, b.name = "Savanna", b.key = "savanna";
  b.grassA = hex(0xbca66c), b.grassB = hex(0xab935e), b.grassDark = hex(0x8f7b50), b.meadow = hex(0xc6b27c);  // (tawny, dry-season grass, not a gold lawn)
  b.turf = hex(0xb39a58), b.rockA = hex(0xa8947a), b.rockB = hex(0x8f7c66), b.sand = hex(0xc98a5a);
  b.verge = hex(0xc0825a), b.snow = hex(0xe6dcc0);
  b.strata[0] = hex(0xb09a7c), b.strata[1] = hex(0x9c866c), b.strata[2] = hex(0xbfa888), b.strata[3] = hex(0x8a7660);
  b.waterTop = hex(0x6fa3a8);
  b.relief = 0.3f, b.mountains = 0.22f, b.lakes = 0.6f;
  b.snowLine = 3000, b.treeLine = 900;
  b.trees = {"acacia", 3}, b.highTrees = {"acacia", 3}, b.forest = 0.13f;
  b.rocks = {"kopje", 3}, b.cover = {"savgrass", 2}, b.house = {"rondavel", 0}, b.animal = {};
  b.clouds = 9;
  b.trailDirt = hex(0xb5683c), b.trailWorn = hex(0xcf8656);
  b.light.sunDir = {-0.62f, 0.5f, -0.6f};
  b.light.sunColor = {1.6f, 1.38f, 1.0f};
  b.light.skyColor = {0.5f, 0.56f, 0.66f};
  b.light.groundColor = {0.36f, 0.3f, 0.2f};
  b.light.skyTop = {96, 150, 214, 255}, b.light.skyHorizon = {240, 226, 190, 255};
  b.light.haze = 1.35f;
  return b;
}

// Fjords: steep green slopes and dark rock falling into deep, dark water,
// snow on the tops, mountains straight up out of the far shore; birches
// by the water, red wooden houses, waterfalls.
Biome fjord() {
  Biome b = alpine();
  b.id = BiomeId::Fjord, b.name = "Fjords", b.key = "fjord";
  b.trailDirt = hex(0x6e6454), b.trailWorn = hex(0x968c7a);  // (granite grit over thin peat)
  b.grassA = hex(0x6f8b4f), b.grassB = hex(0x5f7d46), b.grassDark = hex(0x4a623a), b.meadow = hex(0x869a5a);  // (rough and dark, not a lawn)
  b.turf = hex(0x6e8e52), b.rockA = hex(0x70747a), b.rockB = hex(0x565a62), b.sand = hex(0x8c8c88);
  b.verge = hex(0x928c7e);
  b.strata[0] = hex(0x6a6e74), b.strata[1] = hex(0x5a5e66), b.strata[2] = hex(0x7a7e84), b.strata[3] = hex(0x4e525a);
  b.waterTop = hex(0x12303f);
  b.relief = 1.35f, b.mountains = 1.1f, b.lakes = 0.5f, b.sea = true, b.fjord = true, b.falls = true;
  b.snowLine = 130, b.treeLine = 40;
  b.trees = {"tree", 3}, b.highTrees = {"pine", 3}, b.forest = 0.7f;  // (and green birches, most of the trees by the water: core/scenery.cpp)
  b.cover = {"lupin", 2}, b.house = {"fjordhouse", 4}, b.animal = {"sheep", 3}, b.animalScale = 1.0f;
  b.clouds = 22;
  b.light.sunDir = {-0.55f, 0.5f, -0.6f};
  b.light.sunColor = {1.38f, 1.32f, 1.2f};
  b.light.skyColor = {0.45f, 0.55f, 0.7f};
  b.light.groundColor = {0.25f, 0.28f, 0.26f};
  b.light.skyTop = {96, 140, 190, 255}, b.light.skyHorizon = {208, 222, 232, 255};
  b.light.haze = 1.25f;
  return b;
}

// Provence in July: lavender in rows to the foot of pale limestone hills,
// vineyards and wheat between, umbrella pines and olives, stone farmhouses
// with blue shutters, a hard blue sky.
Biome provence() {
  Biome b = tuscany();
  b.id = BiomeId::Provence, b.name = "Provence lavender", b.key = "provence";
  b.grassA = hex(0xb2b668), b.grassB = hex(0x9ea85a), b.grassDark = hex(0x84904c), b.meadow = hex(0xcdc67a);
  b.turf = hex(0xbdb478), b.verge = hex(0xe2d6b6), b.rockA = hex(0xdad2be), b.rockB = hex(0xc2baa6);
  b.strata[0] = hex(0xe0d6c0), b.strata[1] = hex(0xcabfa6), b.strata[2] = hex(0xeae2ce), b.strata[3] = hex(0xb8ad94);
  b.trailDirt = hex(0xb98a5c), b.trailWorn = hex(0xd9b98a);  // the ochre of Roussillon
  b.relief = 0.75f, b.mountains = 0.5f, b.lakes = 0.2f, b.fields = true, b.lavender = true;
  b.snowLine = 1500, b.treeLine = 500;
  b.trees = {"olive", 2}, b.highTrees = {"stonepine", 2}, b.forest = 0.32f;
  b.cover = {"poppy", 2}, b.house = {"mas", 4}, b.animal = {"sheep", 3}, b.animalScale = 1.0f;
  b.clouds = 4;
  b.light.sunDir = {-0.5f, 0.66f, -0.55f};
  b.light.sunColor = {1.8f, 1.5f, 1.12f};
  b.light.skyColor = {0.42f, 0.54f, 0.78f};
  b.light.groundColor = {0.38f, 0.32f, 0.26f};
  b.light.skyTop = {62, 132, 224, 255}, b.light.skyHorizon = {222, 226, 226, 255};
  return b;
}

// A valley in Japan in the week the cherries flower: blossom along the
// road and the river, cedars dark on the hills above, bamboo, farmhouses
// under thatch and tile, a temple and its pagoda, snow still on the peaks.
Biome sakura() {
  Biome b = alpine();
  b.id = BiomeId::Sakura, b.name = "Cherry blossom valley", b.key = "sakura";
  b.trailDirt = hex(0x7a6650), b.trailWorn = hex(0xa69276);  // (pale sandy loam)
  b.grassA = hex(0x8aae63), b.grassB = hex(0x77a058), b.grassDark = hex(0x5e874c), b.meadow = hex(0xa2bf70);
  b.turf = hex(0x8aa868), b.verge = hex(0xb8b49c), b.rockA = hex(0x8c8e8a), b.rockB = hex(0x70746e);
  b.relief = 1.05f, b.mountains = 0.95f, b.lakes = 0.45f, b.petals = true;
  b.snowLine = 380, b.treeLine = 230;
  b.trees = {"sakura", 3}, b.highTrees = {"cedar", 2}, b.forest = 0.66f;
  b.cover = {"azalea", 3}, b.house = {"minka", 4}, b.animal = {"sika", 3}, b.animalScale = 1.0f;
  b.clouds = 12;
  b.light.sunDir = {-0.55f, 0.55f, -0.6f};
  b.light.sunColor = {1.5f, 1.38f, 1.26f};
  b.light.skyColor = {0.48f, 0.56f, 0.72f};
  b.light.groundColor = {0.32f, 0.3f, 0.28f};
  b.light.skyTop = {110, 166, 226, 255}, b.light.skyHorizon = {242, 228, 230, 255};
  b.light.haze = 1.3f;
  return b;
}

// A city at night: dark streets under lamps, shopfronts and signs lit in
// pink and blue, blocks of flats with a window lit here and there
// stepping up behind them to towers, a purple glow on the sky.
Biome neon() {
  Biome b = alpine();
  b.id = BiomeId::Neon, b.name = "Neon city at night", b.key = "neon";
  b.grassA = hex(0x3c4450), b.grassB = hex(0x343c48), b.grassDark = hex(0x2a303a), b.meadow = hex(0x3a5446);
  b.turf = hex(0x38404a), b.verge = hex(0x5a5e68), b.rockA = hex(0x4a4e58), b.rockB = hex(0x3a3e48), b.sand = hex(0x4a4a50);
  b.strata[0] = hex(0x444852), b.strata[1] = hex(0x3a3e48), b.strata[2] = hex(0x4e525c), b.strata[3] = hex(0x34383f);
  b.waterTop = hex(0x1a2244);
  b.trailDirt = hex(0x50525c), b.trailWorn = hex(0x7c7e88);  // gravel
  b.relief = 0.3f, b.mountains = 0.25f, b.lakes = 0.25f, b.city = true;
  b.snowLine = 4000, b.treeLine = 1000;
  b.trees = {"tree", 3}, b.highTrees = {"tree", 3}, b.forest = 0.1f;
  b.cover = {}, b.house = {"shop", 3}, b.animal = {};
  b.clouds = 0;
  b.light.sunDir = {-0.35f, 0.8f, -0.45f};  // the moon, high
  b.light.sunColor = {0.42f, 0.48f, 0.74f};
  b.light.skyColor = {0.2f, 0.21f, 0.42f};
  b.light.groundColor = {0.22f, 0.12f, 0.24f};  // the signs, off the wet street
  b.light.skyTop = {8, 10, 34, 255}, b.light.skyHorizon = {70, 38, 96, 255};
  b.light.haze = 1.2f, b.light.glow = 1;
  return b;
}

// The South West Coast Path (Cornwall and Devon): the trail along the cliff
// tops with the sea always on one side, fields on the other; short sheep-bitten
// turf, heather and gorse on the headlands, bracken down the steep slopes
// (the "hogsback" falling to the cliffs), dark slate and granite cliffs, and
// coves of golden sand below. Few trees, bent by the wind, in the combes.
Biome coastPath() {
  Biome b = alpine();
  b.id = BiomeId::CoastPath, b.name = "Coast path", b.key = "coastpath";
  b.grassA = hex(0x7d9a4a), b.grassB = hex(0x6c8c40), b.grassDark = hex(0x58703a), b.meadow = hex(0x8faa58);
  b.turf = hex(0x8c8a58), b.rockA = hex(0x6b655c), b.rockB = hex(0x56514a), b.sand = hex(0xd9c393);
  b.verge = hex(0xa8987a), b.waterTop = hex(0x2f7f9a);
  b.strata[0] = hex(0x6e675d), b.strata[1] = hex(0x5c564e), b.strata[2] = hex(0x787064), b.strata[3] = hex(0x4f4a44);
  b.relief = 0.8f, b.mountains = 0.3f, b.lakes = 0.4f, b.sea = true, b.cliffs = true, b.heath = true;
  b.snowLine = 1500, b.treeLine = -30;
  b.trees = {"hawthorn", 2}, b.highTrees = {"hawthorn", 2}, b.forest = 0.12f;
  b.cover = {"heather", 2}, b.house = {"croft", 0}, b.animal = {"sheep", 3}, b.animalScale = 1.0f;
  b.trailDirt = hex(0x766a5a), b.trailWorn = hex(0xa09684);  // (slate and granite grit, as the coast)
  b.clouds = 14;
  b.light.sunDir = {-0.55f, 0.55f, -0.6f};
  b.light.sunColor = {1.55f, 1.42f, 1.22f};
  b.light.skyColor = {0.44f, 0.56f, 0.72f};
  b.light.groundColor = {0.3f, 0.3f, 0.24f};
  b.light.skyTop = {96, 150, 210, 255}, b.light.skyHorizon = {222, 232, 238, 255};
  return b;
}

// Spring woods: the same English valley woods as the Autumn ones in late
// April and May (reference: project file spring/reference-photos.jpg): beech
// in its first lime-green leaf, oak a yellower green, the floor under them
// carpeted with bluebells and, in the damp hollows, wild garlic; cow parsley
// along the edges and hawthorn ("May") white with blossom in the glades.
Biome spring() {
  Biome b = autumn();
  b.id = BiomeId::Spring, b.name = "Spring woods", b.key = "spring";
  b.grassA = hex(0x7fa443), b.grassB = hex(0x6a9139), b.grassDark = hex(0x4f6e30), b.meadow = hex(0x93b450);
  b.turf = hex(0x6f8f3e), b.verge = hex(0x8d8a5e);
  b.trees = {"spring", 4}, b.highTrees = {"spring", 4}, b.forest = 0.85f;
  b.cover = {"bluebell", 2}, b.house = {"cottage_spring", 0}, b.animal = {"deer", 4}, b.animalScale = 1.0f;
  b.trailDirt = hex(0x5e4630), b.trailWorn = hex(0x8c7254);
  b.clouds = 12;
  // A May morning: a higher, whiter sun than October's, a softer blue sky.
  b.light.sunDir = {-0.5f, 0.62f, -0.6f};
  b.light.sunColor = {1.58f, 1.46f, 1.2f};
  b.light.skyColor = {0.44f, 0.54f, 0.68f};
  b.light.groundColor = {0.24f, 0.3f, 0.16f};
  b.light.skyTop = {104, 150, 206, 255}, b.light.skyHorizon = {226, 232, 230, 255};
  return b;
}

// Each biome's own photo-scanned ground (Poly Haven, CC0; the library is
// core/material.h's kMaterialLibrary): what its rock, its trails and its
// turf are really like, after reference photos of each kind of place. A
// slot not set here keeps the shared default. The patches are a second
// photo through the first, in drifts of `patch` metres with uneven edges
// (where one stands higher, it shows first): fallen leaves through the
// grass in the English woods, wet churned mud along the line of a trail.
GroundLook groundLook(BiomeId id) {
  GroundLook g;
  auto set = [&](Material m, const char* layer, float key = 1) {
    g.slot[int(m) - 1].layer = materialLayer(layer), g.slot[int(m) - 1].key = key;
  };
  auto patches = [&](Material m, const char* layer, float amount, float size, float key) {
    GroundSlot& s = g.slot[int(m) - 1];
    s.variant = materialLayer(layer), s.amount = amount, s.patch = size, s.variantKey = key;
  };
  // The boulders' moss and lichen (GroundLook rockMoss, rockLichen, moss).
  switch (id) {
    case BiomeId::Autumn: g.rockMoss = 0.7f, g.rockLichen = 0.3f, g.moss = {82, 96, 40, 255}; break;  // (dulled for the season)
    case BiomeId::Spring: g.rockMoss = 0.75f, g.rockLichen = 0.25f, g.moss = {88, 108, 38, 255}; break;
    case BiomeId::Moor: g.rockMoss = 0.25f, g.rockLichen = 0.8f, g.moss = {108, 116, 58, 255}; break;  // (open hill: lichen grey, moss in the cracks)
    case BiomeId::Fjord: g.rockMoss = 0.6f, g.rockLichen = 0.6f, g.moss = {96, 112, 52, 255}; break;
    case BiomeId::Volcano: g.rockMoss = 0.5f, g.rockLichen = 0.35f, g.moss = {92, 116, 48, 255}; break;  // (under the redwoods)
    case BiomeId::Alpine: g.rockMoss = 0.2f, g.rockLichen = 0.6f, g.moss = {104, 112, 60, 255}; break;
    case BiomeId::Coast:
    case BiomeId::CoastPath: g.rockMoss = 0.1f, g.rockLichen = 0.7f, g.moss = {110, 114, 62, 255}; break;  // (sea air: lichen, little moss)
    case BiomeId::Sakura: g.rockMoss = 0.55f, g.rockLichen = 0.3f, g.moss = {100, 122, 52, 255}; break;
    case BiomeId::Winter: g.rockMoss = 0.55f, g.rockLichen = 0.4f, g.moss = {232, 236, 242, 255}, g.rockCover = "snow"; break;  // (snow on their tops)
    case BiomeId::Tuscany:
    case BiomeId::Provence: g.rockMoss = 0.05f, g.rockLichen = 0.5f, g.moss = {112, 110, 66, 255}; break;
    case BiomeId::Rainforest: g.rockMoss = 0.8f, g.rockLichen = 0.15f, g.moss = {72, 92, 36, 255}; break;  // (dripping wet: moss over nearly all of it)
    case BiomeId::Savanna: g.rockMoss = 0, g.rockLichen = 0.45f, g.moss = {112, 110, 66, 255}; break;  // (sun-baked granite, grey and rust lichen)
    default: break;  // (the rest have no boulders of their own)
  }
  // The far land's cover (GroundLook farFields ..; reference photos in
  // project files realism/refs-far-cover): the British country's walled
  // and hedged fields and its bracken; the dry south's olive groves and
  // scrub; the savanna's lone acacias.
  auto far = [&](float fields, float patches, float lone, Color a, Color b) {
    g.farFields = fields, g.farPatches = patches, g.farLone = lone, g.farA = a, g.farB = b;
  };
  switch (id) {
    case BiomeId::Moor: far(0.5f, 0.55f, 0.05f, hex(0x665538), hex(0x4e4038)); break;  // (rust bracken on the sides, dark heather on the tops, in-bye fields below)
    case BiomeId::Autumn: far(0.9f, 0.35f, 0.14f, hex(0x7a5028), hex(0x6a5a3a)); break;  // (Devon's small hedged fields, hedgerow oaks)
    case BiomeId::Spring: far(0.9f, 0.25f, 0.14f, hex(0x5a7a2a), hex(0x6a7438)); break;  // (bracken still green)
    case BiomeId::Coast:
    case BiomeId::CoastPath: far(0.8f, 0.5f, 0.06f, hex(0x4a5a2a), hex(0x5a4a3c)); break;  // (gorse and heather on the cliff tops)
    case BiomeId::Tuscany: far(0.8f, 0.3f, 0.12f, hex(0x4a5230), hex(0x9a8450)); break;  // (macchia; stubble)
    case BiomeId::Provence: far(0.6f, 0.45f, 0.1f, hex(0x4e5838), hex(0x8a8a6a)); break;  // (garrigue)
    case BiomeId::Sakura: far(0.7f, 0.25f, 0.08f, hex(0x4a5e30), hex(0x7a7a48)); break;
    case BiomeId::Alpine: far(0.0f, 0.3f, 0.08f, hex(0x34442a), hex(0x8a8458)); break;  // (dwarf pine; sun-dried turf)
    case BiomeId::Fjord: far(0.3f, 0.35f, 0.08f, hex(0x46562e), hex(0x6a5e48)); break;  // (birch scrub; heath)
    case BiomeId::Savanna: far(0.0f, 0.3f, 0.16f, hex(0x8a7444), hex(0x6a6a3a)); break;  // (the acacias dotted over it)
    case BiomeId::Canyon: far(0.0f, 0.2f, 0.05f, hex(0x5a5a3a), hex(0x8a6a4a)); break;  // (juniper)
    case BiomeId::Dunes: far(0.0f, 0.4f, 0.04f, hex(0x5a5a40), hex(0x6a5848)); break;  // (grey dune, heath)
    case BiomeId::Winter: far(0.0f, 0.0f, 0.05f, hex(0x707070), hex(0x707070)); break;  // (spruce dots in the snow)
    default: far(0.0f, 0.2f, 0.06f, hex(0x4a5a2a), hex(0x6a6a48)); break;  // (Rotorua and the rainforest: their woods)
  }
  switch (id) {
    case BiomeId::Alpine:
    case BiomeId::Fjord: g.farCrags = 1.0f; break;
    case BiomeId::Moor: g.farCrags = 0.6f; break;
    case BiomeId::Winter: g.farCrags = 0.6f; break;
    case BiomeId::Coast:
    case BiomeId::CoastPath: g.farCrags = 0.45f; break;
    case BiomeId::Autumn:
    case BiomeId::Spring: g.farCrags = 0.3f; break;
    default: break;
  }
  // The trail's character (GroundLook trailWidth ..; trail_wear.h), from
  // reference photos of each kind of place (Geograph, the biome sheets;
  // 2026-12-17 review): moor bridleways a metre of pale grit in places,
  // braided round the wet; coast paths stony and split into two or three
  // lines on the cliff tops; strade bianche white and wide; woodland
  // singletrack narrow, half buried in leaves.
  auto trail = [&](float width, float swell, float braid, float stones, float leaves, float pack) {
    g.trailWidth = width, g.trailSwell = swell, g.trailBraid = braid;
    g.trailStones = stones, g.trailLeaves = leaves, g.trailPack = pack;
  };
  switch (id) {
    case BiomeId::Moor: trail(1.5f, 0.7f, 0.45f, 0.6f, 0.0f, 0.45f); break;
    case BiomeId::Coast:
    case BiomeId::CoastPath: trail(1.35f, 0.6f, 0.35f, 0.5f, 0.0f, 0.45f); break;
    case BiomeId::Tuscany: trail(1.5f, 0.5f, 0.1f, 0.55f, 0.0f, 0.6f); break;
    case BiomeId::Provence: trail(1.3f, 0.5f, 0.2f, 0.55f, 0.0f, 0.5f); break;
    case BiomeId::Alpine: trail(1.2f, 0.4f, 0.2f, 0.6f, 0.0f, 0.3f); break;
    case BiomeId::Fjord: trail(1.2f, 0.5f, 0.25f, 0.6f, 0.1f, 0.3f); break;
    case BiomeId::Canyon: trail(1.1f, 0.5f, 0.3f, 0.45f, 0.0f, 0.35f); break;
    case BiomeId::Savanna: trail(1.3f, 0.5f, 0.35f, 0.25f, 0.0f, 0.3f); break;
    case BiomeId::Autumn: trail(1.3f, 0.4f, 0.15f, 0.15f, 0.55f, 0.15f); break;
    case BiomeId::Spring: trail(1.2f, 0.4f, 0.15f, 0.1f, 0.25f, 0.1f); break;
    case BiomeId::Rainforest: trail(1.1f, 0.4f, 0.2f, 0.0f, 0.35f, 0.05f); break;
    case BiomeId::Volcano: trail(1.2f, 0.4f, 0.15f, 0.05f, 0.35f, 0.1f); break;
    case BiomeId::Dunes: trail(1.2f, 0.5f, 0.2f, 0.0f, 0.2f, 0.3f); break;
    case BiomeId::Sakura: trail(1.2f, 0.3f, 0.1f, 0.3f, 0.1f, 0.3f); break;
    default: break;  // (Winter's groomed snow, Neon)
  }
  // The woodland floor under the canopy (GroundLook floorA ..; world_ps
  // floorCover), from the reference photos (2026-12-17 review: the woods
  // read as a lawn with dapples): English oak and beech woods deep in
  // leaves, in spring last year's leaves under moss and twigs; spruce,
  // pine and redwood groves on a bed of needles; the rainforest's brown
  // litter; Schoorl's pines on needles over pale sand.
  auto floor = [&](const char* a, const char* b, float amount, float key) {
    g.floorA = a, g.floorB = b, g.floorAmount = amount, g.floorKey = key;
  };
  switch (id) {
    case BiomeId::Autumn: floor("autumn_leaves", "leaf_litter", 0.95f, 0.35f); break;
    case BiomeId::Spring: floor("woodland_floor", "mossy_litter", 0.85f, 0.3f); break;
    case BiomeId::Alpine: floor("pine_litter", "needles", 0.85f, 0.3f); break;
    case BiomeId::Fjord: floor("pine_litter", "mossy_litter", 0.7f, 0.3f); break;
    case BiomeId::Volcano: floor("pine_litter", "leaf_litter", 0.9f, 0.3f); break;
    case BiomeId::Rainforest: floor("leaf_litter", "woodland_floor", 0.85f, 0.35f); break;
    case BiomeId::Dunes: floor("pine_sand", "pine_litter", 0.85f, 0.3f); break;
    case BiomeId::Sakura: floor("woodland_floor", nullptr, 0.3f, 0.5f); break;
    default: break;  // (open country, Winter's snow, Neon)
  }
  g.farConifer = id == BiomeId::Alpine || id == BiomeId::Fjord || id == BiomeId::Winter || id == BiomeId::Dunes || id == BiomeId::Volcano;
  switch (id) {
    // The turf (Grass) fills a third of the picture on a trail, most of it
    // within a dozen metres (survey 2026-12-23), so each place gets a scan
    // of the kind of ground it has, at its life size: close-cropped grass
    // (dry_grass: the higher its key, the more of the biome's own green
    // it takes; keyed wholly it is a lawn, so its straw shows a little)
    // with patches of herbs and bare earth ("grass") or moss and needles
    // through it. Until then all of them shared one photo, of a gravel path.
    case BiomeId::Alpine:  // limestone crags, stony trails, grazed turf, moss and conifer needles under the pines
      set(Material::Rock, "limestone"), set(Material::Dirt, "stony_trail"), set(Material::Grass, "dry_grass", 0.95f);
      patches(Material::Grass, "moss_needles", 0.35f, 9, 0.6f);
      break;
    case BiomeId::Autumn:  // Lustleigh Cleave: granite boulders, patches of churned mud
      set(Material::Rock, "granite", 0.6f);
      // (Not the leaf-litter scan through the grass: on the Xbox its leaves
      // read as cobbles, and the trail faded into them. To revisit.)
      set(Material::Grass, "woodland_floor", 0.85f);
      patches(Material::Grass, "leafy_grass", 0.35f, 12, 0.8f);
      patches(Material::Dirt, "tyre_mud", 0.3f, 10, 0.95f);
      break;
    case BiomeId::Spring:  // green and leafy: last year's leaves under moss, soft mud on the trail
      // (The trail keeps the shared dirt, with mud in patches, keyed to its
      // colour: a whole mud photo, or its own orange-brown, read as a strip
      // painted along the line, its fallen leaves flaring orange.)
      set(Material::Rock, "granite", 0.6f), set(Material::Grass, "woodland_floor", 0.7f);
      patches(Material::Grass, "mossy_litter", 0.4f, 14, 0.35f);
      patches(Material::Dirt, "leafy_mud", 0.35f, 10, 0.9f);
      break;
    case BiomeId::Rainforest:  // (its Ground is the litter under the canopy, and the stream beds)
      // (Mossy rock in its own colours, the biome's only a third: its
      // mossrock models' lime-green faces, keyed wholly, were a neon lump.)
      // The trail keeps the shared Dirt, packed clay with churned mud in
      // patches: on the litter's own photo (as it was until 2026-12-09) the
      // worn line couldn't be seen at all, nothing but the cleared plants
      // marking it. A trail through a rainforest is bare, packed, often
      // muddy clay, the litter kicked off it.
      set(Material::Rock, "mossy_rock", 0.35f), set(Material::Ground, "leafy_mud");
      patches(Material::Ground, "mossy_litter", 0.4f, 12, 0.8f);
      patches(Material::Dirt, "tyre_mud", 0.3f, 10, 0.95f);
      break;
    case BiomeId::Moor:  // Dartmoor: lichened granite tors, tussocky dry grass, churned mud
      set(Material::Rock, "granite", 0.6f), set(Material::Dirt, "stony_path"), set(Material::Grass, "dry_grass");
      patches(Material::Grass, "moss_needles", 0.25f, 11, 0.7f);
      patches(Material::Dirt, "tyre_mud", 0.3f, 10, 0.95f);
      break;
    case BiomeId::Fjord:  // ice-scoured granite, stony paths, needles under the spruce
      set(Material::Rock, "mossy_rock", 0.35f), set(Material::Dirt, "stony_trail"), set(Material::Grass, "dry_grass", 0.95f);
      patches(Material::Grass, "moss_needles", 0.45f, 10, 0.75f);
      break;
    case BiomeId::Winter:
      set(Material::Rock, "granite"), set(Material::Dirt, "stony_path");
      break;
    case BiomeId::Coast:
    case BiomeId::CoastPath:  // slate and granite sea cliffs, real beach sand, a stony coast path
      set(Material::Rock, "sea_rock"), set(Material::Sand, "beach"), set(Material::Dirt, "stony_path");
      set(Material::Grass, "dry_grass", 0.95f);
      patches(Material::Grass, "grass", 0.35f, 8, 0.6f);
      break;
    case BiomeId::Tuscany:
      set(Material::Dirt, "stony_path"), set(Material::Grass, "dry_grass", 0.55f);
      patches(Material::Grass, "grass", 0.3f, 10, 0.6f);
      break;
    case BiomeId::Provence:  // pale limestone garrigue
      set(Material::Rock, "limestone"), set(Material::Dirt, "stony_trail");
      break;
    case BiomeId::Sakura:
      set(Material::Rock, "granite"), set(Material::Dirt, "stony_path"), set(Material::Grass, "dry_grass", 0.95f);
      patches(Material::Grass, "grass", 0.35f, 8, 0.6f);
      break;
    case BiomeId::Savanna:  // red laterite earth, sun-dried grass
      set(Material::Dirt, "laterite"), set(Material::Grass, "dry_grass");
      break;
    case BiomeId::Volcano:  // Rotorua: pale rhyolite, redwood needles under the groves
      set(Material::Rock, "granite", 0.6f), set(Material::Grass, "woodland_floor", 0.8f);
      patches(Material::Grass, "moss_needles", 0.35f, 12, 0.6f);
      break;
    case BiomeId::Dunes:  // Schoorl: fine pale sand, needles under the pines, grey dune grass
      set(Material::Sand, "beach"), set(Material::Dirt, "beach", 0.6f), set(Material::Ground, "needles", 0.5f);
      set(Material::Grass, "dry_grass");
      patches(Material::Grass, "moss_needles", 0.25f, 12, 0.7f);
      break;
    default:  // Canyon (tuned on the shared set), Neon
      break;
  }
  return g;
}

const Biome* table() {
  static const Biome* t = [] {
    static Biome a[kBiomeCount] = {alpine(), autumn(), canyon(), winter(), coast(), tuscany(), moor(), dunes(), volcano(), rainforest(), savanna(), fjord(), provence(), sakura(), coastPath(), spring(), neon()};
    for (Biome& b : a) b.light.ground = groundLook(b.id), b.light.ground.trailDirt = b.trailDirt, b.light.ground.trailWorn = b.trailWorn, b.light.ground.grassTone = grassToneOf(b.id), b.light.ground.grassSat = grassSatOf(b.id);
    for (Biome& b : a) {
      b.light.ground.waterChop = b.sea ? 1.0f : 0.6f;
      // (Peat: a moor's tarns brown to black, a dune slack's pool and a
      // wood's or a jungle's water stained with leaves; the mountains' clear.)
      switch (b.id) {
        case BiomeId::Moor: b.light.ground.waterPeat = 0.9f; break;
        case BiomeId::Dunes: b.light.ground.waterPeat = 0.7f; break;
        case BiomeId::Rainforest: b.light.ground.waterPeat = 0.55f; break;
        case BiomeId::Autumn: case BiomeId::Spring: b.light.ground.waterPeat = 0.45f; break;
        case BiomeId::Savanna: b.light.ground.waterPeat = 0.5f; break;
        default: break;
      }
    }
    return a;
  }();
  return t;
}

}  // namespace

std::string PropSet::pick(float r) const {
  if (variants <= 0) return name;
  int k = std::clamp(int(r * float(variants)), 0, variants - 1);
  return name + "_" + std::to_string(k);
}

GroundLook courseGround(const Course& c) {
  GroundLook g = biome(c.biome).light.ground;
  // A real place's ground (only Lustleigh Cleave so far, in the autumn
  // woods' light, which already has its granite and churned mud): the
  // Dartmoor bridleways are stony. (Dry-grass patches through the turf
  // were tried: under the woods' palette they read as bare sand.)
  if (c.surveyed()) g.slot[int(Material::Dirt) - 1].layer = materialLayer("stony_path");
  return g;
}

std::vector<int> groundLayers(const GroundLook& g) {
  std::vector<int> v;
  auto add = [&](int l) {
    if (l >= 0 && std::find(v.begin(), v.end(), l) == v.end()) v.push_back(l);
  };
  for (int i = 0; i < kMaterialLayers; i++) {
    add(g.slot[i].layer >= 0 ? g.slot[i].layer : i);
    if (g.slot[i].amount > 0) add(g.slot[i].variant);
  }
  if (g.floorAmount > 0)
    for (const char* n : {g.floorA, g.floorB})
      if (n) add(materialLayer(n));
  if (g.rockCover) add(materialLayer(g.rockCover));
  return v;
}

const Biome& biome(BiomeId id) { return table()[std::clamp(int(id), 0, kBiomeCount - 1)]; }
const char* biomeKey(BiomeId id) { return biome(id).key; }

bool biomeFromKey(const std::string& key, BiomeId* out) {
  for (int i = 0; i < kBiomeCount; i++)
    if (key == table()[i].key) {
      *out = BiomeId(i);
      return true;
    }
  return false;
}

BiomeId stageBiome(int scenery, unsigned rideSeed, int index) {
  if (scenery >= 1 && scenery <= kRideBiomes) return BiomeId(scenery - 1);
  // Mixed: walk a shuffled order of every biome, reshuffling each lap so
  // the same one never comes twice running.
  int lap = index / kRideBiomes, at = index % kRideBiomes;
  std::vector<int> o(kRideBiomes);
  int prevLast = -1;
  for (int l = 0; l <= lap; l++) {
    for (int i = 0; i < kRideBiomes; i++) o[size_t(i)] = i;
    std::mt19937 rng(rideSeed * 2654435761u + unsigned(l) * 40503u + 11u);
    // std::shuffle's algorithm isn't fixed by the standard; this is, so a
    // ride's biomes are the same on every build.
    for (int i = kRideBiomes - 1; i > 0; i--) std::swap(o[size_t(i)], o[rng() % unsigned(i + 1)]);
    // Don't start a lap with the biome the last one ended on.
    if (o.front() == prevLast) std::swap(o.front(), o.back());
    prevLast = o.back();
  }
  return BiomeId(o[size_t(at)]);
}

std::string climbName(BiomeId id, unsigned seed) {
  // Plain ASCII: the HUD font has no accents.
  static const char* kNames[kBiomeCount][8] = {
      {},
      {"Beech Hanger", "Oakwood Hill", "Foxholes Bank", "Kingswood Climb", "Bramble Edge", "Owl Wood Hill",
       "Hazel Hollow", "Chestnut Ride"},
      {"Red Rock Pass", "Coyote Mesa", "Slickrock Rim", "Hoodoo Ridge", "Lizard Butte", "Painted Wall",
       "Juniper Notch", "Sandstone Saddle"},
      {"Frostpeak Pass", "Snowdrift Col", "Icefall Ridge", "Polar Saddle", "Whiteout Hill", "Glacier Gap",
       "Pinecone Pass", "Blizzard Brow"},
      {"Gull Head", "Lighthouse Hill", "Cap Bleu", "Smugglers Climb", "Seal Point", "Cliff Top Road",
       "Saltwind Rise", "Kestrel Head"},
      {"Passo del Cipresso", "Monte Uliveto", "Colle del Vino", "Poggio del Sole", "Passo del Grano",
       "Monte Girasole", "Colle Rosso", "Poggio Antico"},
      {"Heather Pike", "Black Fell", "Curlew Moss", "Stag Brow", "Grey Mare Rigg", "Bog Hall Bank",
       "Windy Knott", "Peat Moss Edge"},
      {"Hargen Dune", "Klimduin", "Pine Ridge", "Crowberry Hill", "Blowout Bank", "Sea Buckthorn Rise",
       "Wind Gap", "Old Dune Climb"},
      {"Crater Road", "Cinder Cone", "Lava Tongue Climb", "Mount Ember", "Black Sand Rise", "Fumarole Pass",
       "Obsidian Ridge", "Ash Col"},
      {"Toucan Ridge", "Cloud Forest Road", "Jaguar Pass", "Mist Falls Climb", "Orchid Hill", "Howler Gap",
       "Canopy Col", "Liana Rise"},
      {"Acacia Rise", "Kopje Road", "Baobab Hill", "Lion Rock", "Zebra Crossing Climb", "Red Earth Rise",
       "Giraffe Gap", "Waterhole Hill"},
      {"Troll Ladder", "Eagle Road", "Fjord View Climb", "Stave Church Hill", "Waterfall Bends", "Glacier Gap",
       "North Cape Rise", "Seter Pass"},
      {"Col de la Lavande", "Mont Mistral", "Montee des Cigales", "Cote des Oliviers", "Ochre Cliffs Climb", "Windmill Hill",
       "Col du Berger", "Giant of Provence"},
      {"Blossom Pass", "Thousand Gates Climb", "Cedar Shrine Road", "Pagoda Hill", "Crane Ridge", "Tea Field Rise",
       "Moon Bridge Climb", "Snow Monkey Pass"},
      {"Gull Rock Head", "Pentire Steps", "Zawn Climb", "Polgarrow Point", "Carn Du Rise", "Smugglers Steps",
       "Chough Head", "Wheal Grey Cliff"},
      {"Bluebell Bank", "Ramsons Hollow", "Cuckoo Wood Hill", "May Tree Rise", "Blackbird Lane", "Primrose Brow",
       "Wren's Climb", "Hanger Hill"},
      {"Skyline Drive", "Neon Heights", "Midnight Hill", "Arcade Rise", "Overpass Climb", "Radio Tower Road",
       "Lantern Street Climb", "Last Train Hill"},
  };
  if (id == BiomeId::Alpine) return "";
  return kNames[int(id)][seed % 8];
}

std::vector<Segment> trailify(const std::vector<Segment>& segs, unsigned seed) {
  std::mt19937 rng(seed * 7u + 3u);
  std::uniform_real_distribution<float> u(0, 1);
  std::vector<Segment> out;
  for (const Segment& s : segs) {
    float left = s.length;
    bool up = u(rng) < 0.5f;
    while (left > 0) {
      // A pair: the same length steeper then easier (or the other way).
      float piece = 30 + 85 * u(rng);
      if (left < 2 * piece + 60) piece = left / 2;
      if (piece < 25) {  // too short to split: keep it as it is
        Segment t = s;
        t.length = left;
        out.push_back(t);
        break;
      }
      float j = 1.5f + 3.0f * u(rng);
      // Keep both halves inside what a trainer can sensibly do.
      j = std::min({j, 15.0f - s.grade, s.grade + 12.0f});
      j = std::max(0.0f, j);
      for (int k = 0; k < 2; k++) {
        Segment t = s;
        t.length = piece;
        t.grade = s.grade + ((k == 0) == up ? j : -j);
        out.push_back(t);
      }
      left -= 2 * piece;
      up = !up;
    }
  }
  return out;
}

int trailGrade(const Course& c, float s, float span) {
  float steepest = 0;
  for (float a = std::max(0.0f, s); a + 50 <= std::min(c.length, s + span); a += 10)
    steepest = std::max(steepest, (c.heightAt(a + 50) - c.heightAt(a)) / 50 * 100);
  return steepest < 4 ? 0 : steepest < 7.5f ? 1 : steepest < 11 ? 2 : 3;
}

float autumnWoods(float x, float z, uint32_t courseSeed) {
  // (The old woods' patches, seed 103 on from the course's, now only
  // thinning the canopy a little; and glades and fields a few hundred
  // metres apart.)
  const float patch = smoothstep(-0.15f, 0.2f, fbm(x * 0.008f, z * 0.008f, courseSeed + 103, 3));
  const float glade = smoothstep(0.28f, 0.45f, fbm(x * 0.011f, z * 0.011f, courseSeed + 252, 2));
  return (0.72f + 0.28f * patch) * (1 - glade);
}

float woodsAt(const Course& c, float x, float z) {
  if (!c.real()) return autumnWoods(x, z, c.seed);
  const float w = c.place->woods(x + c.placeX, z + c.placeZ);
  return w <= 0 ? 0.0f : w * (0.8f + 0.2f * autumnWoods(x, z, c.seed));
}

float brackenAt(const Course& c, float x, float z) {
  if (!c.surveyed() || c.place->land->heath.h.empty()) return 0;
  const float px = x + c.placeX, pz = z + c.placeZ;
  if (!c.place->land->heath.covers(px, pz)) return 0;
  const float heath = c.place->land->heath.at(px, pz);
  if (heath <= 0) return 0;
  // (In the place's own frame, so a drift runs on from one stage to the next.)
  const float drift = smoothstep(-0.22f, -0.02f, fbm(px * 0.021f, pz * 0.021f, 911, 2)), ragged = smoothstep(-0.34f, -0.05f, fbm(px * 0.11f, pz * 0.11f, 913, 2));
  return heath * drift * ragged;
}

bool woodsMapped(const Course& c) { return englishWoods(c.biome) || (c.place && c.place->invented); }

void springFloor(float x, float z, uint32_t courseSeed, float* bluebells, float* ramsons) {
  const float b = fbm(x * 0.018f, z * 0.018f, courseSeed + 271, 3), r = fbm(x * 0.026f, z * 0.026f, courseSeed + 272, 2);
  *ramsons = smoothstep(0.12f, 0.36f, r);
  // (Bluebells and ramsons crowd each other out: a drift gives way to the garlic.)
  *bluebells = smoothstep(-0.35f, 0.05f, b) * (1 - *ramsons);
}

float rotoruaGroves(float x, float z, uint32_t courseSeed) {
  // (Groves a few hundred metres across, between them the pines and the bush.)
  return smoothstep(0.0f, 0.22f, fbm(x * 0.0042f, z * 0.0042f, courseSeed + 151, 3));
}

float rotoruaGeo(float x, float z, uint32_t courseSeed) {
  // Steaming ground in small fields, tens of metres to a hundred across,
  // kilometres apart, with ragged edges. (The same at every scale the
  // land and the scenery read it at.)
  const float big = fbm(x * 0.0055f, z * 0.0055f, courseSeed + 161, 3);
  const float edge = 0.12f * fbm(x * 0.05f, z * 0.05f, courseSeed + 162, 2);
  return smoothstep(0.33f, 0.48f, big + edge);
}

float schoorlWoods(float x, float z, uint32_t courseSeed) {
  // (Plantations hundreds of metres across, with open dune between them.)
  return smoothstep(-0.12f, 0.16f, fbm(x * 0.0048f, z * 0.0048f, courseSeed + 191, 3));
}

float schoorlBlowout(float x, float z, uint32_t courseSeed) {
  // Bare white sand where the wind has broken through the cover: hollows
  // tens of metres across with ragged edges, more out in the open than
  // under the pines (the caller weighs that, and the steep faces).
  const float big = fbm(x * 0.011f, z * 0.011f, courseSeed + 193, 3);
  const float edge = 0.1f * fbm(x * 0.07f, z * 0.07f, courseSeed + 194, 2);
  return smoothstep(0.26f, 0.4f, big + edge);
}

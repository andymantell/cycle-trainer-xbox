// The scene's light and the lens it is seen through: what a biome or the
// time of day sets, and what the renderer reads. Plain data.
#pragma once
#include "camera.h"
#include <vector>

#include "rl.h"

// What the land's photo materials are in a biome (biome.cpp's groundLook):
// for each Material slot (Rock .. Snow, core/material.h), which layer of
// the scanned library it shows, and a second layer laid over it in
// patches (leaf litter through the grass, wet mud along the trail).
struct GroundSlot {
  int layer = -1;          // kMaterialLibrary layer; -1: the slot's own (id - 1)
  int variant = -1;        // the patches' layer; -1: none
  float amount = 0;        // how much of the slot they cover, 0..1
  float patch = 18;        // how big they are, metres
  float key = 1;           // how far the vertex colour sets the photo's colour: 1 wholly (the biome's palette), 0 the photo's own
  float variantKey = 0.3f; // the same for the patches
};
struct GroundLook {
  GroundSlot slot[7];
  // The boulders' skin (world_ps, scenery.cpp rocksToDetail): how far moss
  // covers them (0 none .. 1 a damp wood's, all but the overhangs), how
  // much crusted lichen spots the bare stone, and the moss's colour (it
  // keys the moss photo). In the photos of Lustleigh Cleave the boulders
  // under the oaks are green all over their tops and down their sides,
  // and grey with lichen out on the open moor.
  float rockMoss = 0, rockLichen = 0;
  Color moss = {112, 128, 52, 255};
  // What covers their tops (a material library layer): moss, or in deep
  // winter snow, lying on what faces up and banked round the foot, never a
  // green moss on a stone in the snow (Xbox a51e949: a sunk boulder's flat
  // top, mossy, read as a green slab lying on the snow under a reindeer).
  const char* rockCover = "mossy_rock";
  // A trail's bare earth (Biome::trailDirt): world_ps draws the worn line
  // in it over the land's own look (core/trail_wear.h).
  Color trailDirt = {120, 96, 70, 255};
  // The trail's own character (core/trail_wear.h; biome.cpp, from reference
  // photos of each kind of place, 2026-12-17): shape (width, how much that
  // swells and narrows along the way, how often a second line splits off),
  // how stony its bed is, how much leaf litter lies over it, and how far
  // its packed middle goes towards trailWorn (paler, greyer: trodden hard).
  float trailWidth = 1, trailSwell = 0, trailBraid = 0;
  float trailStones = 0, trailLeaves = 0, trailPack = 0;
  Color trailWorn = {150, 130, 104, 255};
  // The woodland floor under the canopy (world_ps floorCover; 2026-12-17
  // review): a kMaterialLibrary layer of leaf litter or needles (nullptr:
  // none), a second in patches through it, how much (0..1), and how far the
  // land's colour keys it (0 the photo's own colours).
  const char* floorA = nullptr;
  const char* floorB = nullptr;
  float floorAmount = 0, floorKey = 0.4f;
  // The far land's cover (d3d12/farcover.hlsli): how much the flat ground
  // out in the skirt is cut into fields (walls, hedges), how much of it
  // lies in patches of farA (on the valley sides: bracken, gorse, scrub)
  // and farB (the tops and gentle ground: heather, dry grass), and how
  // often a lone tree stands in the open, 0..1 each.
  float farFields = 0, farPatches = 0, farLone = 0;
  bool farConifer = false;  // its woods spruce and pine: narrow dark cones
  // Grey crags breaking out of the far steep ground, with scree fans under
  // them, 0..1 (farcover.hlsli; 2026-12-22 review): fells, fjord walls,
  // the moor's tors; none where the hills are farmed or wooded smooth.
  float farCrags = 0;
  Color farA = {110, 80, 48, 255}, farB = {84, 70, 60, 255};
  // The grass's tone (core/grass.h grassToneOf; 2026-12-22 review): the
  // blades' colour and the land's beyond them times this, so a green
  // sward isn't lime (1, 1, 1: as the photo leaves it).
  Vector3 grassTone = {1, 1, 1};
  float grassSat = 1.0f;  // and how saturated (grassSatOf): 1 as the photo
  // Open water's wind waves (water_ps; 2026-12-22 review): 1 the sea's,
  // less on the lakes inland; the weather's cloud adds to it.
  float waterChop = 0.6f;
  // How brown the lakes and pools are (open_water.hlsli waterBody): 0 clear,
  // 1 black with peat, as off a moor.
  float waterPeat = 0;
};
// The photos (layers of core/material.h's library) that ground is drawn with:
// its slots', their patches', the woodland floor's and the boulders' cover.
std::vector<int> groundLayers(const GroundLook& g);

struct Light {
  Vector3 sunDir = {-0.55f, 0.62f, -0.56f};  // towards the sun: low, from the front left
  Vector3 sunColor = {1.55f, 1.32f, 1.05f};
  Vector3 skyColor = {0.42f, 0.52f, 0.68f};
  Vector3 groundColor = {0.30f, 0.26f, 0.20f};
  Color skyTop = {118, 170, 222, 255}, skyHorizon = {226, 236, 238, 255};
  float haze = 1;  // how thick the air is: 2 brings the distance haze in to half as far
  float glow = 0;  // night: this much of their own light from the brightest colours (signs, windows, lamps, road paint)
  float varnish = 0;  // desert varnish: dark streaks down steep rock faces, 0..1

  // The weather (weather.h); a biome's own light is a fair day's, all 0.
  // skyFrom: the sun the biome's sky colours were tuned for (the sky is
  // scaled to them there, so a lower sun dims and reddens it as it should);
  // zero: sunDir.
  Vector3 skyFrom = {0, 0, 0};
  float cloud = 0;       // 0: fair-weather cumulus .. 1: overcast
  float mist = 0;        // the mist's thickness at its floor, extinction per metre (0: none)
  float mistFloor = 0;   // world y below which the mist is at its thickest
  float mistDepth = 25;  // metres over which it thins by e above its floor
  float wet = 0;         // 0 dry .. 1 soaked: darker, glossier ground and puddles
  float rain = 0;        // 0 none .. 1 a downpour: falling rain, rings in the puddles
  // Weather that arrives (weather.h Front): a band of rain cloud that comes
  // over the land, passes and goes. cloud, wet and rain above are what it
  // is where the rider is; outside the band the sky is frontClear.
  float frontX = 0, frontZ = 0;  // the way it travels (unit, world x z)
  float frontLead = 0;           // metres its leading edge is past the rider (below 0: still to come)
  float frontDepth = 0;          // how deep the band is, metres; 0: no front
  float frontClear = 0;          // the cloud outside it (as cloud)
  GroundLook ground;  // the land's scanned materials
};

struct Lens {
  float focusY = 0.5f;  // screen height of the sharp band, 0 top .. 1 bottom
  float bandHalf = 0.07f;
  float radius = 7.0f;  // blur radius in pixels at 1080p
  float fade = 0;       // white-out for stage changes
  // The clip planes and haze; fogEnd 0 takes them from how far the camera
  // is from its target (the overview's, see overviewDepth).
  DepthRange depth{1, 60000, 0, 0};
};

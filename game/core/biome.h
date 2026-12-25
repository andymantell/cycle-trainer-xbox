// Biomes and bikes. A biome is everything that makes a stage look like a
// particular kind of place: how the land is shaped (alpine valleys, red
// rock terraces, an island in the sea), its colours, which trees, houses,
// animals and odd bits of furniture stand on it, and the light. A ride can
// stay in one biome or move through them, a new one each stage.
//
// The bike is the other choice: a road bike on tarmac, or a mountain bike
// on singletrack, a line of dirt a foot wide that weaves through the trees,
// folds into tight switchbacks, banks its bends and is waymarked like a
// trail centre. Its grades are
// broken into short punchy pitches round the same average, and dirt and an
// upright position cost more watts for the same speed.
#pragma once
#include <string>
#include <vector>

#include "course.h"
#include "rl.h"
#include "light.h"

constexpr int kBiomeCount = 17;  // BiomeId and Bike are in course.h
// The biomes a ride can go to: the first kRideBiomes of BiomeId. Neon city
// (the last) is retired: Andy never rides a mountain bike through a city
// (2026-12-05). Its data stays so it could come back.
constexpr int kRideBiomes = kBiomeCount - 1;

// One kind of prop: `variants` models named name_0..name_{n-1}, or just
// `name` when variants is 0.
struct PropSet {
  std::string name;
  int variants = 0;
  std::string pick(float r) const;  // r in [0, 1)
  bool empty() const { return name.empty(); }
};

struct Biome {
  BiomeId id;
  const char* name;  // "Autumn woods"
  const char* key;   // "autumn", for --biome

  // The land.
  Color grassA, grassB, grassDark, meadow, turf, rockA, rockB, snow, sand, verge;
  Color strata[4], waterTop;  // strata: the bands in cliff faces
  float relief = 1;     // hills away from the road
  float mountains = 1;  // the mountains at the block's edges
  float lakes = 1;      // how readily hollows fill with water
  float snowLine = 0, treeLine = 0;  // metres added to the alpine lines
  bool snowy = false;     // snow lies everywhere but cliffs and the road
  bool frozen = false;    // lakes are ice: no ripples
  bool terraces = false;  // red rock: the land steps in cliffs and ledges
  bool sea = false;       // the block's edges fall away into the sea
  bool fields = false;    // a patchwork of fields on the gentle ground
  bool heath = false;     // purple and brown heather patches
  bool dunes = false;     // sand dunes: long crests across the wind, sharp on the lee side
  bool volcano = false;   // a volcano on the island and another out at sea (shapes.h)
  bool lavender = false;  // with fields: most of them lavender, the rest vines, wheat and sunflowers
  bool petals = false;    // fallen blossom: the grass is pink in drifts
  bool city = false;      // a city by the road, its blocks stepping up away from it; lamps along the street
  bool fjord = false;     // with sea: across a reach of water the land stands straight up into mountains (shapes.h)
  bool falls = false;     // waterfalls down the steep ground by the road
  // with sea: not an island but a coastline, the sea along one side of the
  // whole stage, the trail along the cliff tops above it (Terrain::coast)
  bool fells = false;     // the mountains are fells: low, smooth, rounded domes (Lapland), not ridged peaks
  bool cliffs = false;
  float oasis = 0;        // > 0: trees only grow within this many metres above the water
  bool usRoad = false;    // American road paint: a double yellow centre line, white edges
  Color trailDirt, trailWorn;  // a mountain bike trail's surface and its worn line

  // Scenery.
  PropSet trees, highTrees;  // lowland, and towards the tree line
  float forest = 1;          // tree density
  PropSet rocks, cover, house, animal;
  float animalScale = 1.2f;
  int clouds = 16;

  Light light;
};

const Biome& biome(BiomeId id);
// The ground of a course's stage: its biome's, or a real place's own.
GroundLook courseGround(const Course& c);
const char* biomeKey(BiomeId id);
bool biomeFromKey(const std::string& key, BiomeId* out);

// Which biome stage `index` of a ride is in. scenery 0 is "Mixed": every
// stage somewhere new, never the same twice running (the first is random
// from the ride's seed). scenery 1..kRideBiomes fixes it.
BiomeId stageBiome(int scenery, unsigned rideSeed, int index);

// A made-up name for a climb in this biome (Alpine keeps colName).
std::string climbName(BiomeId id, unsigned seed);

// Trail-centre grades: each segment broken into pitches of 30 to 115 m,
// alternately steeper and easier than its grade by up to 4.5%, in pairs of
// equal length so the climbing (and so the work) stays the same. Labels and
// effort flags are kept.
std::vector<Segment> trailify(const std::vector<Segment>& segs, unsigned seed);

// A trail-centre grade for the trail from s over the next `span` metres,
// by its steepest 50 m: 0 green, 1 blue, 2 red, 3 black.
int trailGrade(const Course& c, float s, float span);

// Autumn woods, after photos of Lustleigh Cleave and Dartmoor's valley
// oakwoods in October: the valley sides wooded from end to end under a
// closed canopy, open ground only in glades and small fields, not woods
// dotted over open grassland. How wooded (0..1) it is at x, z: the
// scenery's trees and the land's leaf-litter floor (and the grass) all
// read it. courseSeed: the Course's seed.
float autumnWoods(float x, float z, uint32_t courseSeed);
// The same for a stage (x, z in its frame): on a real place's stage (place.h)
// where the map has woods, the seed's patches only varying the canopy a
// little inside them; elsewhere autumnWoods.
float woodsAt(const Course& c, float x, float z);
// How thick the bracken stands (0..1) on a surveyed place's open heath: in
// drifts with turf between them. 0 anywhere else.
float brackenAt(const Course& c, float x, float z);
bool woodsMapped(const Course& c);  // whether woodsAt says where this stage's trees are (else: noise)

// The English woods, autumn and spring: the same valley oakwood, wooded end
// to end (autumnWoods says where), in October's colours or in May's first
// leaf over bluebells and wild garlic.
// The Spring woods' floor under the trees (0..1 each): bluebells in broad
// drifts tens of metres across, and wild garlic in its own patches, thicker
// where the ground is damp (the caller adds that). The land's colour and
// the scenery's flowers read the same noise, so the plants stand on their
// own colour and the far floor carries the carpet on.
void springFloor(float x, float z, uint32_t courseSeed, float* bluebells, float* ramsons);
inline bool englishWoods(BiomeId id) { return id == BiomeId::Autumn || id == BiomeId::Spring; }

// Rotorua (the Volcano stage): how far into one of the redwood groves
// (0..1) a point is, and how far into a field of steaming geothermal ground
// (0..1: the edge where the stunted kanuka grows, 1 the grey mud and white
// sinter where nothing does). The land's colour and the scenery read the
// same noise. courseSeed: the Course's seed.
float rotoruaGroves(float x, float z, uint32_t courseSeed);
float rotoruaGeo(float x, float z, uint32_t courseSeed);

// The Schoorl dunes (the Dunes stage): how far into one of the pine
// plantations (0..1) a point is, and how far into a blowout of bare sand
// (0..1). The land's colour and the scenery read the same noise.
// courseSeed: the Course's seed.
float schoorlWoods(float x, float z, uint32_t courseSeed);
float schoorlBlowout(float x, float z, uint32_t courseSeed);

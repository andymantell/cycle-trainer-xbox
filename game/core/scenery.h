// Everything that stands on the land: the road surface and its paint,
// trees, rocks, flowers, hamlets, cows, marmots, and on a climb the km stones, camper
// vans and the col's sign; merged into static tiles. Clouds are kept apart to drift.
// Building is CPU only (worker thread safe once parts are preloaded);
// upload() needs the GL context.
#pragma once
#include <atomic>
#include <map>
#include <string>
#include <vector>

#include "course.h"
#include "detail.h"
#include "grass.h"
#include "meshes.h"
#include "perches.h"
#include "road.h"
#include "terrain.h"

// A long low model (a row of a crop, +X along it) laid on sloping ground:
// turned along dir (level, unit length) and tipped to the land's fall
// along its length (`half` metres each way) and across its width.
Matrix layAlong(const Terrain& t, Vector3 p, Vector3 dir, float half, float halfWidth);

struct Scenery {
  struct Cloud {
    int kind;
    Vector3 pos;
    float scale, yaw, speed;
  };
  std::vector<Tile> tiles;
  FarGroups farGroups;  // the tiles' far layers merged in blocks (meshes.h), for the scene pass
  Mesh clouds[2]{};
  std::vector<Cloud> cloudList;
  TiledSoup soup{64, true};  // full detail and far stand-ins
  // The trail's ribbon and what else lies on the land as part of it (texture
  // coordinates as the land's: world_ps), again on its own, for the kept
  // ground (ground_cache.h), which wants it without what stands round it.
  TiledSoup groundSoup{64};
  std::vector<Tile> groundTiles;
  float nearReach = 0;       // full detail kept this far from the road (metres)
  // The plants, rocks and logs scattered about: where each stands (x, z)
  // and how far its foot reaches: x, z, radius.
  // None reaches within lineClear of the road's or trail's centre line.
  std::vector<Vector4> scatter;
  float lineClear = 0;
  // Tuscany's hilltop farms: the house (where it stands, the way it faces)
  // and its white gravel drive, house end first, out to the road (or, on a
  // trail, away from it to the map's edge: the farm's own way out).
  struct Farm {
    Vector3 house;
    float yaw;
    std::vector<Vector3> drive;
  };
  std::vector<Farm> farms;
  struct Fall {
    Vector3 top, foot;
    // The falling water: a few strands side by side, each top down, four
    // points across at each step (at -1, -0.4, 0.4 and 1 of its own half
    // width), for the land's water (Terrain::addFall), which draws it in
    // the water's own pass.
    std::vector<std::vector<Vector3>> strands;
    std::vector<Vector3> lips;  // where each curtain off a ledge lands (spray)
    Vector3 dir{};              // the way it runs (level, unit)
    // Where its water goes after the pool: a brook to the road, then on
    // from the far side down the slope (or, over a trail, one brook
    // straight across it); centre lines, as cut (Terrain::addChannel).
    std::vector<std::vector<Vector3>> streams;
  };
  // Water standing in the trail's mud (trailSurface): flat sheets at each
  // puddle's level, for the land's water pass (Terrain::addPuddles).
  Soup puddles;
  // The riding line over the stones laid on a trail (rock gardens, ledges,
  // drops' lips), worked out from the stones themselves: what a wheel
  // rolling over them does, over the trail's own line (Road::over).
  std::vector<Road::Over> rideOver;
  // What a trail comes upon by the way (scenery.cpp naturalOddities).
  struct Oddity {
    enum Kind { SteppingStones, LowTrunk, Squeeze } kind;
    float s;         // course distance
    float room = 0;  // a low trunk's height over the trail; the gap between a squeeze's boulders, metres
  };
  std::vector<Oddity> oddities;
  // The stones that stand in a stream or at its edge (channelStones, a
  // fall's pool), as set down: what its water runs round (stream_sim.h).
  // reach: how far out the furthest of it is from its origin, at most.
  struct Wading {
    std::string name;
    Matrix m;
    float reach;
  };
  std::vector<Wading> wading;
  std::vector<Fall> falls;   // the waterfalls that come down by the road (rainforest)
  // Steam rising (volcano: the crater's plume, the fumaroles): drawn moving
  // in the water's pass by Terrain::addSteam. r is its width at the mouth,
  // h how high it rises, lean how far it drifts downwind by the top.
  struct Steam {
    Vector3 base;
    float r, h;
    Vector3 lean;
  };
  std::vector<Steam> steam;
  // Where the trail or road goes through a dry-stone wall (walls.h), by s.
  std::vector<float> wallGates;
  std::vector<Vector3> herds;  // where each herd of animals grazes (the savanna's; the cows' and sheep's pastures)
  std::vector<Vector3> stock;  // each cow or sheep in the pastures
  // The cows and sheep near enough the line to be seen going about their
  // grazing: not in the tiles, but live (fauna.h), each its kind ("cow",
  // "sheep", "blackface"), pose (the model's number), where it stands, its
  // yaw (as place(): +X turned to (cos, 0, -sin)) and scale.
  struct Grazer {
    std::string kind;
    int pose;
    Vector3 p;
    float yaw, scale;
  };
  std::vector<Grazer> grazers;
  // The herds that aren't stock (deer, sika, reindeer, the savanna's), live
  // too: each animal's kind (fauna.cpp's species), whether it starts with
  // its head up, where it stands, and which herd it is one of.
  struct Beast {
    std::string kind;
    bool up;
    Vector3 p;
    float yaw, scale;
    int herd;
  };
  std::vector<Beast> beasts;
  // What stands where the animals may walk (x, z, how far out it reaches):
  // trunks, rocks, walls, buildings, within kRoam of the line (noteStanding).
  // A wall's are negative: low enough for a running deer to leap.
  std::vector<Vector3> standing;
  // Where the trail cat could get up and sit (a trail's only: perches.h).
  std::vector<Perch> perches;
  struct Shrine {
    Vector3 pos, toRoad;
    bool pagoda;
  };
  // The windmills' sails (fauna.h turns them): the hub, the way the mill faces, its size.
  struct Mill {
    Vector3 hub;
    float yaw, scale;
  };
  std::vector<Mill> mills;
  std::vector<Shrine> shrines;  // the temples and the pagoda (cherry blossom valley); trees keep clear of them
  std::map<std::string, int> placed;  // how many of each model stand on the stage (a "_far" twin counts as its own)
  // On a trail: the trees within a few metres of it (where each stands and
  // how far out it reaches below head height), and how many ferns, tufts,
  // stones and stumps crowd its edges.
  struct Tree {
    Vector3 pos;
    float girth;
  };
  std::vector<Tree> trees;
  int undergrowth = 0;
  // For the sound (soundscape.h): where each tree stands (x, z), and the
  // course distances (every 2 m) where a trail's boardwalk lies. The
  // stage drops treeSpots once its soundscape is built (and what the
  // animals must walk round is noted: noteStanding).
  std::vector<Vector2> treeSpots;
  // The tree line-up's trees (--lineup on), in order: for --look tree:N / trunk:N.
  struct LineupTree {
    std::string name;
    Vector3 p;
    float s, side, height, girth;
  };
  std::vector<LineupTree> lineup;
  // The buildings people live and work in (houses, farms, barns), as
  // placed: for --look house:N, and their context (paths, yards).
  struct House {
    std::string name;
    Vector3 p;
    float yaw;
  };
  std::vector<House> houses;
  // The corners of the panels of the wall round a walled town, on its foot (none on most stages).
  std::vector<Vector3> townWall;
  // Every model set down within kThingReach of the way (not the litter): for
  // --look <model's name>:N, the Nth nearest of them to the rider.
  std::vector<House> things;
  std::vector<float> boards;
  Grass grass;  // the blades near the road (grass.h), drawn in the scene pass only
  Detail detail;  // the small things lying near the road (detail.h): leaves, twigs, ferns, fungi
  // The trees near the road drawn instanced (scenery.cpp putTree), the
  // full model, its mid and far twins by distance, out to where the far
  // layer (their impostors) takes over. (Only the real-height trees, which
  // are too many triangles to copy into each tile: the new oaks so far.)
  Detail treeLayer;
  // tiles' indices by their tile (Tile::kx, kz): which hold a tree square's ground.
  std::map<std::pair<int, int>, std::vector<int>> tileAt;

  void noteStanding(const Terrain& t);
  void noteGround();  // groundSoup, from soup
  void upload();
  void queueUpload(UploadQueue& q);  // the same, a tile at a time
  // (Both send the far layer only: Stage::streamNear sends full detail.)
  void unload();
};

// A low trunk over the trail clears it by this at least: a rider's helmet,
// sat up, and a little. Boulders it squeezes between: this far each side of the line.
constexpr float kDuckClear = 2.0f, kSqueezeHalf = 0.62f;

// How wide a trail's worn line is (the pale dirt the tyres keep bare), and
// how close to its centre a tree's trunk and low branches may come: room
// for the handlebars and the ghost riding beside you.
constexpr float kTrailLine = 0.26f;
constexpr float kTrailClear = 0.95f;
// How far the trail's surface lies over the land under it (just enough
// not to flicker into it).
constexpr float kTrailFlush = 0.025f;
// Half the width of an obstacle across a trail (see obstacle.h).
constexpr float kObstacleHalf = 0.7f;

// Full detail out from the road: always as far as the riding camera sees
// at its usual zoom (it draws tiles up to about 210 m from the road), then
// further while the stage's full detail stays inside the budget, up to as
// far as it sees zoomed all the way out (about 370 m). Past that, tiles
// have only their far stand-ins (see kLodDistance).
constexpr long kNearBudget = 2500000;
constexpr float kNearReachMin = 220;
constexpr float kNearReach = 380;

// Full detail is on the GPU only for the tiles within kStreamIn metres of
// the rider (in x and z): sent a few a frame as they come into range, and
// freed once they're kStreamOut behind. The riding camera draws tiles up
// to about 370 m from the rider, so they're there before they're needed.
constexpr float kStreamIn = 420;
constexpr float kStreamOut = 520;

// Where the waterfalls come down (biomes with falls), into Terrain::fallPlans,
// cutting their pools and brooks into the land: before buildScenery.
void planFalls(const Course& c, const Road& road, Terrain& t);
// Where a fall's brook fords a trail (planFalls), the trail dips down its
// bank, through the water and up the far bank, as the land is cut there:
// its surface (built from the road's line) and the riding line with it.
void dipFords(Road& road, const Terrain& t);

// trim false keeps full detail everywhere (as before the budget), to compare.
// density: trees of the usual (the render quality's treeDensity); under 1
// it also thins the ground cover.
// A trail village's lane runs along the trail from l0 to l1; past each end
// the lane carries on its own way (a spur: centre points 3 m apart, from
// the junction with the trail to the map's edge where it can get there).
void villageLane(const Stretch& st, float* l0, float* l1);
std::vector<std::vector<Vector3>> villageSpurs(const Stretch& st, const Road& road, const Terrain& t);

std::vector<Scenery::Farm> planFarms(const Course& c, const Road& road, const Terrain& t, uint32_t seed);
// The tree line-up (--lineup on, temporary): instead of a biome's scenery,
// every tree model there is side by side along the road, for judging them.
extern std::atomic<bool> gLineup;
// Natural placement (2026-12-17 review): trail-edge plants in stretches, ferns in patches. --placement old: as before.
extern bool gNaturalPlace;
// Fallen trunks and old stumps as they were scanned, in patches (tools/plants/build_deadwood.py). --deadwood old: the modelled ones.
extern bool gDeadwood;
Scenery buildScenery(const Course& c, const Road& road, const Terrain& t, bool trim = true, float density = 1);

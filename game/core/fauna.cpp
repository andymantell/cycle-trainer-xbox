#include "fauna.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "meshes.h"
#include "scene.h"
#include "stage.h"
#include "stage_view.h"
#include "weather.h"

bool gFaunaOn = true;

namespace {

constexpr float kPi = 3.14159265f;
constexpr float kG = 9.81f;

// A kind of bird: its models' name, how fast its wings beat (beats a
// second, flapping), how fast it flies (m/s), and about how big it is
// (wingspan, metres), for how far off it's still worth drawing.
// A mammal's: strides a second at a run, its running speed and its length.
struct Species {
  const char* name;
  float beat, speed, span;
  bool mammal = false;
};

// Life sizes and wingbeats from field guides (RSPB, Cornell's All About
// Birds, NZ Birds Online, BirdLife). A wingbeat rate is the flapping one.
const Species kSpecies[] = {
    // Crows
    {"crow", 3.6f, 11, 0.95f},           // carrion crow
    {"raven", 3.0f, 12, 1.3f},           // common raven
    {"hoodedcrow", 3.6f, 11, 0.95f},
    {"chough", 4.2f, 11, 0.8f},          // red-billed chough (Cornwall)
    {"alpchough", 4.2f, 11, 0.8f},       // Alpine chough
    {"piedcrow", 3.6f, 11, 0.95f},
    {"junglecrow", 3.4f, 11, 1.05f},     // large-billed crow (Japan)
    {"magpie", 4.5f, 9, 0.6f},
    // Raptors
    {"buzzard", 3.0f, 10, 1.2f},
    {"redkite", 2.6f, 10, 1.75f},
    {"goldeneagle", 2.2f, 13, 2.0f},
    {"seaeagle", 2.0f, 12, 2.2f},        // white-tailed eagle
    {"turkeyvulture", 2.2f, 10, 1.75f},
    {"vulture", 2.0f, 11, 2.2f},         // white-backed vulture (Kenya)
    {"blackkite", 2.6f, 10, 1.5f},
    {"harrier", 2.8f, 10, 1.3f},         // swamp harrier, kahu (NZ)
    // Gulls
    {"herringgull", 3.0f, 11, 1.4f},
    {"redbilledgull", 3.4f, 10, 0.95f},
    // Small birds (and a few bigger ones that fly the same way)
    {"robin", 14, 7, 0.22f},
    {"bluetit", 15, 7, 0.19f},
    {"chaffinch", 13, 8, 0.26f},
    {"blackbird", 9, 8, 0.36f},
    {"jay", 7, 8, 0.54f},
    {"stonechat", 14, 7, 0.2f},
    {"goldfinch", 14, 8, 0.23f},
    {"hoopoe", 7, 7, 0.45f},
    {"scrubjay", 8, 8, 0.38f},           // Woodhouse's scrub-jay (Utah)
    {"siberianjay", 8, 8, 0.4f},
    {"wheatear", 13, 8, 0.28f},          // desert wheatear
    {"wagtail", 13, 8, 0.28f},           // white wagtail
    {"fantail", 14, 6, 0.2f},            // piwakawaka (NZ)
    {"tui", 9, 9, 0.4f},
    {"claythrush", 9, 8, 0.38f},         // clay-coloured thrush (Costa Rica)
    {"superbstarling", 10, 9, 0.36f},
    {"roller", 7, 9, 0.52f},             // lilac-breasted roller
    {"whiteeye", 16, 6, 0.17f},          // Japanese white-eye, mejiro
    {"bulbul", 10, 8, 0.36f},            // brown-eared bulbul (Japan)
    // Swallows and swifts
    {"swallow", 7, 10, 0.33f},
    {"swift", 8, 13, 0.42f},
    // Pigeons
    {"woodpigeon", 5.5f, 13, 0.78f},
    {"kereru", 4.5f, 12, 0.75f},
    // Game birds: whirr up, then glide on bowed wings
    {"pheasant", 11, 12, 0.8f},
    {"redgrouse", 11, 13, 0.6f},
    {"willowptarmigan", 11, 12, 0.6f},
    {"rockptarmigan", 11, 12, 0.56f},
    {"chukar", 12, 11, 0.5f},
    {"partridge", 12, 11, 0.48f},        // red-legged partridge
    {"guineafowl", 9, 9, 0.75f},         // helmeted guineafowl
    {"greenpheasant", 11, 12, 0.75f},
    // Herons
    {"greyheron", 2.2f, 9, 1.7f},
    {"whitefacedheron", 2.4f, 9, 1.05f},
    // Parrots
    {"macaw", 4.5f, 12, 1.0f},           // scarlet macaw
    // Mammals (strides a second at a run, m/s, body length)
    {"roedeer", 2.6f, 11, 1.15f, true},
    {"reddeer", 2.2f, 12, 2.0f, true},
    {"sika", 2.5f, 11, 1.3f, true},
    {"muledeer", 2.0f, 10, 1.7f, true},    // bounds stiff-legged (stotting)
    {"reindeer", 2.0f, 7, 1.9f, true},     // semi-domestic: trots off rather than flees
    {"chamois", 2.6f, 10, 1.25f, true},
    {"impala", 2.4f, 13, 1.4f, true},
    {"gazelle", 2.6f, 13, 1.0f, true},     // Thomson's gazelle (Kenya)
    {"dorcasgazelle", 2.6f, 13, 1.0f, true},  // the Sahara's
    {"warthog", 3.0f, 7, 1.3f, true},      // trots off, tail straight up
    {"hare", 3.2f, 13, 0.6f, true},
    {"mountainhare", 3.2f, 12, 0.6f, true},  // in its white winter coat
    {"jackrabbit", 3.0f, 13, 0.6f, true},  // black-tailed jackrabbit
    {"rabbit", 4.0f, 8, 0.4f, true},
    {"greysquirrel", 4.0f, 5, 0.45f, true},
    {"redsquirrel", 4.0f, 5, 0.4f, true},
    {"marmot", 3.5f, 4, 0.55f, true},
    {"coati", 3.0f, 4.5f, 1.0f, true},     // white-nosed coati, tail held up
    {"wallaby", 2.4f, 7, 1.0f, true},      // dama wallaby, hops
    // Insects, made here (insectSoup): wingbeats a second, m/s, wingspan
    {"bfly_peacock", 9, 2.2f, 0.06f},
    {"bfly_white", 10, 2.0f, 0.055f},      // small and large whites
    {"bfly_brimstone", 9, 2.4f, 0.06f},
    {"bfly_redadmiral", 9, 2.6f, 0.065f},
    {"bfly_commonblue", 11, 1.8f, 0.035f},
    {"bfly_swallowtail", 7, 2.2f, 0.08f},
    {"bfly_apollo", 7, 1.8f, 0.075f},
    {"bfly_morpho", 6, 2.6f, 0.13f},       // blue morpho (Costa Rica)
    {"bfly_monarch", 7, 2.4f, 0.09f},      // monarch (NZ) / African monarch (Kenya)
    {"bfly_heath", 11, 1.6f, 0.035f},      // small heath (the moor)
    {"bfly_paintedlady", 9, 2.6f, 0.06f},
    {"dfly_blue", 30, 6, 0.1f},            // emperor / hawker
    {"dfly_red", 30, 5, 0.06f},            // darter
};
constexpr int kSpeciesCount = int(sizeof kSpecies / sizeof kSpecies[0]);

int speciesIndex(const char* name) {
  for (int i = 0; i < kSpeciesCount; i++)
    if (std::strcmp(kSpecies[i].name, name) == 0) return i;
  return -1;
}

// Where along the line an encounter can be: by the trees, away from them,
// at the edge of the two, near water, or anywhere.
enum class Habitat : uint8_t { Any, Open, Woods, Edge, Water };

// A stage's cast: which bird, in which role, about how far apart (metres
// of course), where, and how many at a time.
struct Cast {
  BiomeId biome;
  FaunaRole role;
  const char* sp;
  float spacing;
  Habitat where;
  int lo, hi;
};

using B = BiomeId;
using R = FaunaRole;
using H = Habitat;
// Each place's birds, as they really are there (and are seen from a road
// or a trail): the common, conspicuous ones. Sources noted per place.
const Cast kCasts[] = {
    // The Alps (Swiss/French, summer): golden eagles and ravens over the
    // slopes, flocks of Alpine choughs round the summits and huts, swallows
    // and crag martins round the chalets, rock ptarmigan above the trees,
    // chaffinches in the larch and spruce.
    {B::Alpine, R::Soar, "goldeneagle", 1500, H::Open, 1, 1},
    {B::Alpine, R::Soar, "raven", 1300, H::Any, 1, 2},
    {B::Alpine, R::Flock, "alpchough", 900, H::Open, 6, 18},
    {B::Alpine, R::Hawk, "swallow", 1100, H::Open, 2, 5},
    {B::Alpine, R::Flush, "rockptarmigan", 1400, H::Open, 1, 4},
    {B::Alpine, R::Cross, "chaffinch", 260, H::Edge, 1, 1},
    // English woods in autumn (Devon, Lustleigh Cleave): buzzards mewing
    // over the valley, rooks and jackdaws (crows) over the fields, jays
    // busy with acorns, robins, blue tits and chaffinches, pheasants in
    // the woods' edges, wood pigeons clattering out of the trees, a heron
    // on the river.
    {B::Autumn, R::Soar, "buzzard", 900, H::Any, 1, 2},
    {B::Autumn, R::Flock, "crow", 1100, H::Open, 5, 14},
    {B::Autumn, R::Cross, "robin", 230, H::Woods, 1, 1},
    {B::Autumn, R::Cross, "jay", 450, H::Woods, 1, 1},
    {B::Autumn, R::Cross, "bluetit", 380, H::Woods, 1, 2},
    {B::Autumn, R::Cross, "chaffinch", 420, H::Edge, 1, 1},
    {B::Autumn, R::Flush, "pheasant", 650, H::Edge, 1, 1},
    {B::Autumn, R::Flush, "woodpigeon", 600, H::Woods, 1, 3},
    {B::Autumn, R::Wade, "greyheron", 900, H::Water, 1, 1},
    // English woods in spring (Chilterns-like beech and oak, May): the
    // same, with red kites back over the Chilterns and blackbirds.
    {B::Spring, R::Soar, "buzzard", 1100, H::Any, 1, 2},
    {B::Spring, R::Soar, "redkite", 1000, H::Any, 1, 1},
    {B::Spring, R::Flock, "crow", 1300, H::Open, 4, 10},
    {B::Spring, R::Cross, "blackbird", 260, H::Woods, 1, 1},
    {B::Spring, R::Cross, "robin", 320, H::Woods, 1, 1},
    {B::Spring, R::Cross, "bluetit", 380, H::Woods, 1, 2},
    {B::Spring, R::Cross, "chaffinch", 380, H::Edge, 1, 1},
    {B::Spring, R::Flush, "pheasant", 700, H::Edge, 1, 1},
    {B::Spring, R::Flush, "woodpigeon", 650, H::Woods, 1, 2},
    {B::Spring, R::Hawk, "swallow", 1200, H::Open, 2, 4},
    {B::Spring, R::Wade, "greyheron", 1000, H::Water, 1, 1},
    // Utah red rock: turkey vultures and ravens riding the canyon updrafts,
    // violet-green and cliff swallows along the walls, scrub-jays in the
    // pinyon-juniper, chukar on the rocky slopes.
    {B::Canyon, R::Soar, "turkeyvulture", 700, H::Any, 1, 3},
    {B::Canyon, R::Soar, "raven", 1100, H::Any, 1, 2},
    {B::Canyon, R::Hawk, "swallow", 1300, H::Any, 2, 5},
    {B::Canyon, R::Cross, "scrubjay", 500, H::Any, 1, 1},
    {B::Canyon, R::Flush, "chukar", 900, H::Open, 3, 7},
    // Finnish Lapland, late winter: few birds; ravens, Siberian jays that
    // come to see who's there, willow ptarmigan in white bursting out of
    // the snow by the willows.
    {B::Winter, R::Soar, "raven", 1300, H::Any, 1, 2},
    {B::Winter, R::Cross, "siberianjay", 700, H::Woods, 1, 2},
    {B::Winter, R::Flush, "willowptarmigan", 800, H::Open, 2, 6},
    // The British seaside (hedged fields, cliffs): herring gulls on the
    // wind, crows and buzzards over the fields, stonechats on the gorse,
    // swallows over the pasture, pheasants and wood pigeons.
    {B::Coast, R::Soar, "herringgull", 600, H::Any, 1, 4},
    {B::Coast, R::Soar, "buzzard", 1300, H::Any, 1, 1},
    {B::Coast, R::Flock, "crow", 1400, H::Open, 4, 10},
    {B::Coast, R::Cross, "stonechat", 330, H::Open, 1, 1},
    {B::Coast, R::Cross, "robin", 450, H::Edge, 1, 1},
    {B::Coast, R::Hawk, "swallow", 900, H::Open, 2, 5},
    {B::Coast, R::Flush, "pheasant", 900, H::Edge, 1, 1},
    {B::Coast, R::Flush, "woodpigeon", 800, H::Any, 1, 3},
    // The South West Coast Path (Cornwall): gulls along the cliffs, choughs
    // back on the Lizard and Penwith, ravens, buzzards, stonechats on the
    // gorse, swallows.
    {B::CoastPath, R::Soar, "herringgull", 450, H::Any, 1, 4},
    {B::CoastPath, R::Flock, "chough", 1200, H::Open, 2, 6},
    {B::CoastPath, R::Soar, "raven", 1500, H::Any, 1, 2},
    {B::CoastPath, R::Soar, "buzzard", 1400, H::Any, 1, 1},
    {B::CoastPath, R::Cross, "stonechat", 300, H::Any, 1, 1},
    {B::CoastPath, R::Hawk, "swallow", 1000, H::Open, 2, 5},
    // Tuscany: buzzards, swifts screaming round the hill towns and swallows
    // over the fields, hoopoes and goldfinches, magpies, red-legged
    // partridges in the stubble and vines, wood pigeons.
    {B::Tuscany, R::Soar, "buzzard", 1100, H::Any, 1, 1},
    {B::Tuscany, R::Hawk, "swift", 800, H::Open, 3, 7},
    {B::Tuscany, R::Hawk, "swallow", 1100, H::Open, 2, 5},
    {B::Tuscany, R::Cross, "goldfinch", 350, H::Any, 1, 3},
    {B::Tuscany, R::Cross, "hoopoe", 800, H::Open, 1, 1},
    {B::Tuscany, R::Cross, "magpie", 600, H::Any, 1, 1},
    {B::Tuscany, R::Flush, "partridge", 900, H::Open, 3, 8},
    {B::Tuscany, R::Flush, "woodpigeon", 900, H::Woods, 1, 2},
    // Provence: much the same round the lavender, with swifts and swallows.
    {B::Provence, R::Soar, "buzzard", 1200, H::Any, 1, 1},
    {B::Provence, R::Hawk, "swift", 800, H::Open, 3, 7},
    {B::Provence, R::Hawk, "swallow", 1100, H::Open, 2, 5},
    {B::Provence, R::Cross, "goldfinch", 350, H::Any, 1, 3},
    {B::Provence, R::Cross, "hoopoe", 900, H::Open, 1, 1},
    {B::Provence, R::Cross, "magpie", 600, H::Any, 1, 1},
    {B::Provence, R::Flush, "partridge", 1000, H::Open, 3, 8},
    // The moor (heather, bog and gullies): red grouse whirring up out of
    // the heather ("go-back, go-back"), ravens and buzzards, crows,
    // stonechats, a heron on the burns.
    {B::Moor, R::Flush, "redgrouse", 450, H::Open, 1, 6},
    {B::Moor, R::Soar, "buzzard", 1200, H::Any, 1, 1},
    {B::Moor, R::Soar, "raven", 1300, H::Any, 1, 2},
    {B::Moor, R::Flock, "crow", 1600, H::Any, 3, 8},
    {B::Moor, R::Cross, "stonechat", 330, H::Any, 1, 1},
    {B::Moor, R::Wade, "greyheron", 1100, H::Water, 1, 1},
    // The Schoorl dunes (birdingplaces.eu, NH Nieuws): woodland birds in
    // the pines, gulls over from the sea, a buzzard over the open dune,
    // wood pigeons clattering out of the trees.
    {B::Dunes, R::Soar, "buzzard", 1300, H::Any, 1, 1},
    {B::Dunes, R::Soar, "herringgull", 1100, H::Any, 1, 3},
    {B::Dunes, R::Cross, "chaffinch", 380, H::Woods, 1, 1},
    {B::Dunes, R::Cross, "robin", 600, H::Woods, 1, 1},
    {B::Dunes, R::Flush, "woodpigeon", 800, H::Woods, 1, 2},
    {B::Dunes, R::Flock, "crow", 1700, H::Open, 2, 5},
    // Rotorua (Whakarewarewa forest, the lakes): kahu quartering, tui and
    // fantails in the bush (the fantail follows walkers for the insects
    // they put up), kereru, red-billed gulls and white-faced herons round
    // the lake, welcome swallows.
    {B::Volcano, R::Soar, "harrier", 900, H::Any, 1, 1},
    {B::Volcano, R::Cross, "fantail", 260, H::Woods, 1, 1},
    {B::Volcano, R::Cross, "tui", 400, H::Woods, 1, 1},
    {B::Volcano, R::Flush, "kereru", 700, H::Woods, 1, 1},
    {B::Volcano, R::Soar, "redbilledgull", 1100, H::Water, 1, 3},
    {B::Volcano, R::Hawk, "swallow", 1100, H::Open, 2, 4},
    {B::Volcano, R::Wade, "whitefacedheron", 900, H::Water, 1, 1},
    // Costa Rica's forest: turkey vultures over the canopy, scarlet macaws
    // flying in pairs and calling, clay-coloured thrushes.
    {B::Rainforest, R::Soar, "turkeyvulture", 900, H::Any, 1, 3},
    {B::Rainforest, R::Flock, "macaw", 800, H::Any, 2, 4},
    {B::Rainforest, R::Cross, "claythrush", 400, H::Any, 1, 1},
    // Kenya's bushed grassland: vultures wheeling, black kites, superb
    // starlings and lilac-breasted rollers, helmeted guineafowl in flocks,
    // pied crows round the settlements.
    {B::Savanna, R::Soar, "vulture", 700, H::Any, 2, 6},
    {B::Savanna, R::Soar, "blackkite", 1200, H::Any, 1, 1},
    {B::Savanna, R::Cross, "superbstarling", 350, H::Any, 1, 3},
    {B::Savanna, R::Cross, "roller", 700, H::Any, 1, 1},
    {B::Savanna, R::Flush, "guineafowl", 800, H::Open, 5, 12},
    {B::Savanna, R::Flock, "piedcrow", 1600, H::Any, 2, 4},
    // Norway's fjords: white-tailed eagles over the water, herring gulls,
    // hooded crows, white wagtails round the farms, swallows, herons on
    // the shore.
    {B::Fjord, R::Soar, "seaeagle", 1100, H::Any, 1, 1},
    {B::Fjord, R::Soar, "herringgull", 800, H::Any, 1, 3},
    {B::Fjord, R::Flock, "hoodedcrow", 1400, H::Any, 2, 5},
    {B::Fjord, R::Cross, "wagtail", 350, H::Open, 1, 1},
    {B::Fjord, R::Hawk, "swallow", 1100, H::Open, 2, 4},
    {B::Fjord, R::Wade, "greyheron", 1000, H::Water, 1, 1},
    // A Japanese valley in blossom time: black kites (tobi) everywhere,
    // large-billed crows, white-eyes in the blossom, bulbuls, green
    // pheasants, grey herons on the rivers, swallows.
    {B::Sakura, R::Soar, "blackkite", 700, H::Any, 1, 2},
    {B::Sakura, R::Flock, "junglecrow", 1400, H::Any, 2, 5},
    {B::Sakura, R::Cross, "whiteeye", 300, H::Any, 1, 3},
    {B::Sakura, R::Cross, "bulbul", 450, H::Any, 1, 1},
    {B::Sakura, R::Flush, "greenpheasant", 900, H::Edge, 1, 1},
    {B::Sakura, R::Hawk, "swallow", 1100, H::Open, 2, 4},
    {B::Sakura, R::Wade, "greyheron", 1000, H::Water, 1, 1},
    // Mammals, seen by day from a trail or a lane, as they really are there:
    // roe deer at the woods' edge and rabbits and grey squirrels in English
    // woods and fields; red deer on the moor and in Norway; chamois and
    // marmots in the Alps; mule deer and jackrabbits in Utah; reindeer, red
    // squirrels and white mountain hares in Lapland; hares in Tuscany and
    // Provence; dorcas gazelle in the Sahara; dama wallabies round Rotorua
    // (introduced, as all NZ's mammals are); coatis in Costa Rica; impala,
    // gazelle and warthogs in Kenya; sika in Japan.
    {B::Autumn, R::Bolt, "roedeer", 900, H::Edge, 1, 2},
    {B::Autumn, R::Dart, "greysquirrel", 380, H::Woods, 1, 1},
    {B::Autumn, R::Dart, "rabbit", 600, H::Edge, 1, 2},
    {B::Spring, R::Bolt, "roedeer", 1000, H::Edge, 1, 2},
    {B::Spring, R::Dart, "greysquirrel", 420, H::Woods, 1, 1},
    {B::Spring, R::Dart, "rabbit", 450, H::Edge, 1, 3},
    {B::Moor, R::Bolt, "reddeer", 1600, H::Any, 2, 5},
    {B::Moor, R::Bolt, "hare", 1100, H::Open, 1, 1},
    {B::Moor, R::Dart, "rabbit", 700, H::Any, 1, 2},
    {B::Coast, R::Dart, "rabbit", 450, H::Any, 1, 3},
    {B::CoastPath, R::Dart, "rabbit", 450, H::Any, 1, 3},
    {B::Alpine, R::Bolt, "chamois", 1300, H::Open, 1, 4},
    {B::Alpine, R::Dart, "marmot", 500, H::Open, 1, 1},
    {B::Canyon, R::Bolt, "muledeer", 1300, H::Any, 1, 3},
    {B::Canyon, R::Dart, "jackrabbit", 650, H::Any, 1, 1},
    {B::Winter, R::Bolt, "reindeer", 1000, H::Any, 2, 6},
    {B::Winter, R::Dart, "redsquirrel", 700, H::Woods, 1, 1},
    {B::Winter, R::Bolt, "mountainhare", 1300, H::Open, 1, 1},
    {B::Tuscany, R::Bolt, "hare", 1000, H::Open, 1, 1},
    {B::Tuscany, R::Bolt, "roedeer", 1400, H::Edge, 1, 2},
    {B::Provence, R::Bolt, "hare", 1100, H::Open, 1, 1},
    {B::Provence, R::Dart, "rabbit", 800, H::Any, 1, 2},
    {B::Dunes, R::Dart, "rabbit", 900, H::Open, 1, 2},  // (fewer than they were: disease)
    {B::Dunes, R::Dart, "redsquirrel", 800, H::Woods, 1, 1},
    {B::Volcano, R::Bolt, "wallaby", 1300, H::Edge, 1, 2},
    {B::Volcano, R::Dart, "rabbit", 900, H::Open, 1, 2},
    {B::Rainforest, R::Dart, "coati", 900, H::Any, 1, 5},
    {B::Savanna, R::Bolt, "impala", 700, H::Any, 3, 10},
    {B::Savanna, R::Bolt, "gazelle", 1000, H::Open, 3, 8},
    {B::Savanna, R::Bolt, "warthog", 1000, H::Any, 1, 4},
    {B::Fjord, R::Bolt, "reddeer", 1400, H::Any, 1, 3},
    {B::Sakura, R::Bolt, "sika", 1100, H::Edge, 1, 3},
    // Insects, in fair weather: butterflies over the flowers and grass of
    // the open and the woods' edges, dragonflies over the water.
    {B::Spring, R::Flutter, "bfly_brimstone", 260, H::Edge, 1, 2},
    {B::Spring, R::Flutter, "bfly_peacock", 300, H::Edge, 1, 2},
    {B::Spring, R::Flutter, "bfly_white", 300, H::Open, 1, 3},
    {B::Autumn, R::Flutter, "bfly_redadmiral", 450, H::Edge, 1, 1},
    {B::Coast, R::Flutter, "bfly_white", 260, H::Open, 1, 3},
    {B::Coast, R::Flutter, "bfly_commonblue", 300, H::Open, 1, 3},
    {B::Coast, R::Flutter, "bfly_redadmiral", 500, H::Any, 1, 1},
    {B::CoastPath, R::Flutter, "bfly_commonblue", 260, H::Any, 1, 3},
    {B::CoastPath, R::Flutter, "bfly_redadmiral", 500, H::Any, 1, 1},
    {B::Moor, R::Flutter, "bfly_heath", 300, H::Open, 1, 3},
    {B::Alpine, R::Flutter, "bfly_apollo", 300, H::Open, 1, 2},
    {B::Alpine, R::Flutter, "bfly_white", 350, H::Any, 1, 2},
    {B::Tuscany, R::Flutter, "bfly_swallowtail", 350, H::Open, 1, 2},
    {B::Tuscany, R::Flutter, "bfly_white", 300, H::Any, 1, 3},
    {B::Provence, R::Flutter, "bfly_swallowtail", 300, H::Open, 1, 2},
    {B::Provence, R::Flutter, "bfly_commonblue", 250, H::Open, 1, 4},
    {B::Fjord, R::Flutter, "bfly_white", 350, H::Open, 1, 2},
    {B::Sakura, R::Flutter, "bfly_white", 280, H::Any, 1, 3},
    {B::Canyon, R::Flutter, "bfly_paintedlady", 500, H::Any, 1, 2},
    {B::Volcano, R::Flutter, "bfly_monarch", 450, H::Open, 1, 2},
    {B::Rainforest, R::Flutter, "bfly_morpho", 300, H::Any, 1, 2},
    {B::Savanna, R::Flutter, "bfly_monarch", 400, H::Any, 1, 3},
    {B::Spring, R::Flutter, "dfly_blue", 300, H::Water, 1, 2},
    {B::Autumn, R::Flutter, "dfly_red", 400, H::Water, 1, 2},
    {B::Moor, R::Flutter, "dfly_blue", 400, H::Water, 1, 1},
    {B::Alpine, R::Flutter, "dfly_blue", 400, H::Water, 1, 1},
    {B::Tuscany, R::Flutter, "dfly_blue", 400, H::Water, 1, 2},
    {B::Provence, R::Flutter, "dfly_red", 400, H::Water, 1, 2},
    {B::Fjord, R::Flutter, "dfly_blue", 400, H::Water, 1, 1},
    {B::Sakura, R::Flutter, "dfly_red", 300, H::Water, 1, 2},
    {B::Volcano, R::Flutter, "dfly_blue", 400, H::Water, 1, 2},
    {B::Rainforest, R::Flutter, "dfly_red", 350, H::Water, 1, 2},
    {B::Savanna, R::Flutter, "dfly_red", 400, H::Water, 1, 2},
};

// A kind's models on the GPU: its wingbeat, a frame a model, and its held
// poses. Loaded the first time a stage needs it and kept (a few kilobytes).
struct Frames {
  std::vector<Mesh> flap;  // a mammal's: a stride of its run
  Mesh glide{}, fold{}, stand{};
  Mesh graze{}, alert{}, sit{};  // a mammal's held poses
  bool loaded = false;
  bool any() const { return !flap.empty(); }
};
std::map<int, Frames> gFrames;

// An insect's wingbeat, made here: too small to need a modelled one. A
// butterfly is a thin body and two pairs of wings (fore and hind, each a
// fan of three triangles, its ground colour inside and its border
// outside), clapped from up over its back to just below level; a dragonfly
// a long thin body and four narrow wings held out flat, a blur of beats.
struct Paint {
  const char* name;
  Color fore, foreEdge, hind, hindEdge, body;
};
const Paint kPaints[] = {
    {"bfly_peacock", {170, 50, 30, 255}, {60, 40, 35, 255}, {160, 50, 35, 255}, {50, 40, 40, 255}, {40, 30, 25, 255}},
    {"bfly_white", {235, 235, 225, 255}, {90, 90, 90, 255}, {235, 235, 220, 255}, {225, 225, 215, 255}, {60, 60, 55, 255}},
    {"bfly_brimstone", {230, 225, 120, 255}, {220, 215, 110, 255}, {225, 220, 120, 255}, {215, 210, 115, 255}, {90, 90, 60, 255}},
    {"bfly_redadmiral", {35, 30, 30, 255}, {200, 70, 40, 255}, {40, 32, 30, 255}, {190, 65, 40, 255}, {30, 25, 25, 255}},
    {"bfly_commonblue", {110, 140, 220, 255}, {230, 230, 235, 255}, {105, 135, 215, 255}, {225, 225, 230, 255}, {50, 55, 70, 255}},
    {"bfly_swallowtail", {230, 210, 120, 255}, {35, 30, 25, 255}, {225, 205, 115, 255}, {40, 40, 70, 255}, {35, 30, 25, 255}},
    {"bfly_apollo", {235, 235, 230, 255}, {150, 150, 150, 255}, {235, 230, 230, 255}, {200, 70, 60, 255}, {40, 40, 40, 255}},
    {"bfly_morpho", {40, 120, 230, 255}, {25, 25, 30, 255}, {35, 110, 225, 255}, {25, 25, 30, 255}, {40, 35, 30, 255}},
    {"bfly_monarch", {220, 110, 30, 255}, {30, 25, 20, 255}, {215, 105, 30, 255}, {30, 25, 20, 255}, {30, 25, 20, 255}},
    {"bfly_heath", {200, 140, 70, 255}, {150, 110, 70, 255}, {180, 130, 75, 255}, {160, 120, 80, 255}, {80, 60, 40, 255}},
    {"bfly_paintedlady", {215, 120, 60, 255}, {40, 35, 30, 255}, {210, 125, 70, 255}, {60, 45, 35, 255}, {50, 40, 30, 255}},
    {"dfly_blue", {175, 190, 200, 255}, {150, 165, 175, 255}, {175, 190, 200, 255}, {150, 165, 175, 255}, {40, 110, 200, 255}},
    {"dfly_red", {180, 185, 190, 255}, {160, 165, 170, 255}, {180, 185, 190, 255}, {160, 165, 170, 255}, {190, 50, 30, 255}},
};

Soup insectSoup(const Species& sp, float wingUp) {
  const Paint* pt = &kPaints[0];
  for (const Paint& p : kPaints)
    if (std::strcmp(p.name, sp.name) == 0) pt = &p;
  const float s = sp.span;
  const bool dragon = sp.name[0] == 'd';
  Soup out;
  // The body: a thin cross (seen from any side).
  const float bl = dragon ? 0.75f * s : 0.32f * s, bw = dragon ? 0.035f * s : 0.05f * s;
  out.quad({bl * 0.3f, 0, -bw}, {bl * 0.3f, 0, bw}, {-bl * 0.7f, 0, bw}, {-bl * 0.7f, 0, -bw}, pt->body);
  out.quad({bl * 0.3f, -bw, 0}, {bl * 0.3f, bw, 0}, {-bl * 0.7f, bw, 0}, {-bl * 0.7f, -bw, 0}, pt->body);
  for (int side = -1; side <= 1; side += 2) {
    const float c = std::cos(wingUp), sn = std::sin(wingUp);
    auto at = [&](float x, float z) { return Vector3{x, z * sn, float(side) * z * c}; };
    auto fan = [&](Vector2 root, const Vector2* pts, int n, Color in, Color edge) {
      // Ground colour from the root out to the border, the border beyond.
      auto mid = [&](Vector2 q) { return Vector2{root.x + 0.68f * (q.x - root.x), root.y + 0.68f * (q.y - root.y)}; };
      for (int i = 0; i + 1 < n; i++) {
        const Vector2 m0 = mid(pts[i]), m1 = mid(pts[i + 1]);
        out.tri(at(root.x, root.y), at(m0.x, m0.y), at(m1.x, m1.y), in);
        out.quad(at(m0.x, m0.y), at(pts[i].x, pts[i].y), at(pts[i + 1].x, pts[i + 1].y), at(m1.x, m1.y), edge);
      }
    };
    if (dragon) {
      const Vector2 fw[] = {{0.06f * s, 0.5f * s}, {0.02f * s, 0.52f * s}, {-0.04f * s, 0.48f * s}, {-0.05f * s, 0.05f * s}};
      const Vector2 hw[] = {{-0.07f * s, 0.48f * s}, {-0.12f * s, 0.5f * s}, {-0.17f * s, 0.45f * s}, {-0.16f * s, 0.05f * s}};
      fan({0.03f * s, 0}, fw, 4, pt->fore, pt->foreEdge);
      fan({-0.08f * s, 0}, hw, 4, pt->hind, pt->hindEdge);
    } else {
      const Vector2 fw[] = {{0.12f * s, 0.06f * s}, {0.2f * s, 0.42f * s}, {0.08f * s, 0.5f * s}, {-0.12f * s, 0.32f * s}};
      const Vector2 hw[] = {{-0.08f * s, 0.3f * s}, {-0.2f * s, 0.34f * s}, {-0.3f * s, 0.2f * s}, {-0.22f * s, 0.02f * s}};
      fan({0, 0}, fw, 4, pt->fore, pt->foreEdge);
      fan({-0.04f * s, 0}, hw, 4, pt->hind, pt->hindEdge);
    }
  }
  return out;
}

const Frames& framesOf(int sp) {
  Frames& f = gFrames[sp];
  if (f.loaded) return f;
  f.loaded = true;
  if (std::strncmp(kSpecies[sp].name, "bfly_", 5) == 0 || std::strncmp(kSpecies[sp].name, "dfly_", 5) == 0) {
    const bool dragon = kSpecies[sp].name[0] == 'd';
    // (Degrees up from level: a butterfly's wings clap high over its back.)
    const float bfly[] = {80, 45, 5, -10, 20, 55}, dfly[] = {14, -10};
    const float* a = dragon ? dfly : bfly;
    const int n = dragon ? 2 : 6;
    for (int i = 0; i < n; i++) f.flap.push_back(insectSoup(kSpecies[sp], a[i] * kPi / 180).upload());
    return f;
  }
  const bool mam = kSpecies[sp].mammal;
  const std::string base = std::string(mam ? "mam_" : "bird_") + kSpecies[sp].name + "_";
  for (int i = 0;; i++) {
    const std::string n = base + (mam ? "r" : "f") + std::to_string(i);
    if (!hasPart(n)) break;
    f.flap.push_back((mam ? poseSoup(n) : part(n)).upload());
  }
  auto pose = [&](const char* what, Mesh& m) {
    if (hasPart(base + what)) m = (mam ? poseSoup(base + what) : part(base + what)).upload();
  };
  pose("glide", f.glide);
  pose("fold", f.fold);
  pose("stand", f.stand);
  pose("graze", f.graze);
  pose("alert", f.alert);
  pose("sit", f.sit);
  return f;
}

bool habitatAt(const Stage& st, float s, Habitat h) {
  if (h == Habitat::Any) return true;
  if (st.sound.empty()) return h != Habitat::Water;
  const PlaceSound p = st.sound.at(s);
  switch (h) {
    case Habitat::Open: return p.woods < 0.3f;
    case Habitat::Woods: return p.woods > 0.45f;
    case Habitat::Edge: return p.woods > 0.15f && p.woods < 0.8f;
    case Habitat::Water: return std::max({p.brook, p.river, p.lake}) > 0.35f;
    default: return true;
  }
}

// Which side the water is on, for a heron (+1 right).
int waterSide(const Stage& st, float s) {
  if (st.sound.empty()) return 1;
  const PlaceSound p = st.sound.at(s);
  float pan = p.brookPan;
  float lvl = p.brook;
  if (p.river > lvl) lvl = p.river, pan = p.riverPan;
  if (p.lake > lvl) pan = p.lakePan;
  return pan < 0 ? -1 : 1;
}

float lenXZ(Vector3 v) { return std::sqrt(v.x * v.x + v.z * v.z); }
Vector3 flat(Vector3 v) {
  const float l = lenXZ(v);
  return l > 1e-5f ? Vector3{v.x / l, 0, v.z / l} : Vector3{1, 0, 0};
}
Vector3 add(Vector3 a, Vector3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vector3 sub(Vector3 a, Vector3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vector3 mul(Vector3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
float dist(Vector3 a, Vector3 b) {
  const Vector3 d = sub(a, b);
  return std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
}
float ground(const Stage& st, Vector3 p) { return st.terrain->surfaceAt(p.x, p.z); }
// The ground, or the water over it: what an insect flies over.
float insectFloor(const Stage& st, Vector3 p) {
  const Terrain& t = *st.terrain;
  float wy = -1e9f;
  float g = t.surfaceAt(p.x, p.z);
  if (t.channelAt(p.x, p.z, &wy) > 0.5f) g = std::max(g, wy);
  return std::max(g, t.waterY);
}

// Whether a deer would be standing in water there.
bool herdWater(const Stage& st, Vector3 p) {
  const Terrain& t = *st.terrain;
  return t.surfaceAt(p.x, p.z) < t.waterY + 0.3f || t.channelAt(p.x, p.z) > 0.4f || t.riverAt(p.x, p.z) > 0.4f;
}

// How far, along the line ahead of the rider, an encounter comes to life,
// and how far behind it it's let go.
float wakeAhead(FaunaRole r) {
  switch (r) {
    case R::Soar: return 450;
    case R::Flock: return 260;
    case R::Hawk: return 150;
    case R::Cross: return 45;
    case R::Flush: return 90;
    case R::Wade: return 160;
    case R::Bolt: return 220;
    case R::Dart: return 70;
    case R::Flutter: return 40;
    case R::Visit: return 0;
  }
  return 100;
}

}  // namespace

Matrix Fauna::orient(Vector3 pos, Vector3 fwd, float roll, float scale) {
  const float h = lenXZ(fwd);
  const float yaw = std::atan2(-fwd.z, fwd.x);
  const float pitch = std::atan2(fwd.y, std::max(h, 1e-4f));
  Matrix m = MatrixScale(scale, scale, scale);
  m = MatrixMultiply(m, MatrixRotateX(roll));
  m = MatrixMultiply(m, MatrixRotateZ(pitch));
  m = MatrixMultiply(m, MatrixRotateY(yaw));
  return MatrixMultiply(m, MatrixTranslate(pos.x, pos.y, pos.z));
}

// The cows' and sheep's models, each kind's poses (Scenery::Grazer's kind
// and pose), full and far.
struct StockModel {
  std::string kind;
  Mesh pose[4]{}, far[4]{};
};
std::vector<StockModel> gStock;
int stockModel(const std::string& kind) {
  for (size_t i = 0; i < gStock.size(); i++)
    if (gStock[i].kind == kind) return int(i);
  StockModel m;
  m.kind = kind;
  for (int i = 0; i < 4; i++) {
    const std::string n = kind + "_" + std::to_string(i);
    if (hasPart(n)) m.pose[i] = part(n).upload();
    if (hasPart(n + "_far")) m.far[i] = part(n + "_far").upload();
  }
  gStock.push_back(std::move(m));
  return int(gStock.size()) - 1;
}

// The windmill's sails: full, mid and far.
Mesh gSails[3]{};
void loadSails() {
  if (gSails[0].vertexCount || !hasPart("moulin_sails")) return;
  const char* n[] = {"moulin_sails", "moulin_sails_mid", "moulin_sails_far"};
  for (int i = 0; i < 3; i++) gSails[i] = part(hasPart(n[i]) ? n[i] : n[0]).upload();
}

void readyWildlife(const Stage& st) {
  for (const Scenery::Beast& b : st.scenery.beasts) poseSet(b.kind);
  for (const Cast& c : kCasts)
    if (c.biome == st.course.biome && c.role == R::Bolt) poseSet(c.sp);
}

void Fauna::clear() {
  herds_.clear();
  visits_ = false, visitEv_ = -1;
  grazers_.clear();
  mills_.clear();
  events_.clear();
  birds_.clear();
  ready_ = false;
}

void Fauna::arrive(const Stage& st) {
  clear();
  if (!st.scenery.mills.empty()) loadSails();
  for (const Scenery::Mill& m : st.scenery.mills) mills_.push_back({m.hub, m.yaw, m.scale, 0.9f * float(mills_.size())});
  biome_ = st.course.biome;
  rng_.seed(st.course.seed * 7919u + unsigned(biome_) * 104729u + unsigned(st.index) * 31u + 5u);
  const Light light = stageLight(st);
  const float rain = light.rain, wet = light.wet;
  const WeatherKind wk = WeatherKind(st.course.weather);
  const bool overcast = wk == WeatherKind::Overcast || wk == WeatherKind::Showers;
  const bool dim = wk == WeatherKind::Morning;  // mist: no thermals yet
  const float len = st.course.length;
  herds_.arrive(st);
  for (const Scenery::Grazer& z : st.scenery.grazers) {
    Grazer g;
    g.model = stockModel(z.kind);
    g.cow = z.kind == "cow";
    g.pose = z.pose;
    g.p = z.p;
    g.yaw = g.want = z.yaw;
    g.scale = z.scale;
    g.next = r(1, 14);
    grazers_.push_back(g);
  }
  for (const Cast& c : kCasts) {
    if (c.biome != biome_) continue;
    const int sp = speciesIndex(c.sp);
    if (sp < 0 || (!(c.role == R::Bolt && Herds::knows(c.sp)) && !framesOf(sp).any())) continue;  // (its models aren't made yet)
    // Weather: in rain the birds sit it out (no thermals for soaring, no
    // insects up for swallows); under cloud fewer soar.
    float spacing = c.spacing;
    if (c.role == R::Soar) spacing *= rain > 0.2f ? 6.0f : overcast || dim ? 1.8f : 1.0f;
    else if (c.role == R::Hawk) spacing *= rain > 0.2f ? 1e9f : 1.0f;
    // Butterflies and dragonflies fly in sunshine: none in rain or when
    // it's wet, few under cloud or in the cool of the morning or evening.
    else if (c.role == R::Flutter)
      spacing *= rain > 0.05f || wet > 0.4f || wk == WeatherKind::Showers ? 1e9f
                 : overcast                                                 ? 3.5f
                 : dim || wk == WeatherKind::Evening                        ? 2.0f
                                                                            : 1.0f;
    else spacing *= 1.0f + 1.5f * rain + 0.3f * wet;
    if (spacing > 1e6f) continue;
    float s = spacing * r(0.15f, 0.9f);
    while (s < len - 20) {
      // A little further on until the place is right (or give it up).
      float at = s;
      bool ok = false;
      for (int k = 0; k < 12 && at < len - 20; k++, at += 25)
        if (habitatAt(st, at, c.where)) {
          ok = true;
          break;
        }
      if (ok) {
        Event e;
        e.s = at;
        e.role = c.role;
        e.sp = sp;
        e.side = u() < 0.5f ? -1 : 1;
        if (c.role == R::Wade || (c.role == R::Flutter && c.where == H::Water)) e.side = waterSide(st, at);
        e.count = c.lo + int(u() * float(c.hi - c.lo + 1));
        e.count = std::min(e.count, c.hi);
        e.seed = unsigned(rng_());
        events_.push_back(e);
      }
      s = at + spacing * r(0.55f, 1.45f);
    }
  }
  std::sort(events_.begin(), events_.end(), [](const Event& a, const Event& b) { return a.s < b.s; });
  ready_ = true;
}

std::vector<Fauna::Planned> Fauna::plan() const {
  std::vector<Planned> out;
  for (const Event& e : events_) out.push_back({e.role, kSpecies[e.sp].name, e.s});
  return out;
}

std::vector<Fauna::Seen> Fauna::seen() const {
  std::vector<Seen> out;
  for (const Bird& b : birds_)
    if (!((b.role == R::Cross && b.state == 1)) && framesOf(b.sp).any())
      out.push_back({kSpecies[b.sp].name, b.p, b.v, kSpecies[b.sp].span * b.scale, kSpecies[b.sp].mammal});
  for (const Herds::Seen& h : herds_.seen())
    out.push_back({h.kind, h.p, Vector3Length(h.v) > 0.3f ? h.v : h.facing, h.span, true});
  return out;
}

std::vector<std::string> Fauna::watchable() const {
  std::vector<std::string> out;
  for (const Event& e : events_) {
    const Species& sp = kSpecies[e.sp];
    // (Not the songbirds flitting across the trail: there and gone in a second or two.)
    if (sp.mammal || std::strncmp(sp.name, "dfly_", 5) == 0 || e.role == R::Cross) continue;
    if (std::find(out.begin(), out.end(), sp.name) == out.end()) out.push_back(sp.name);
  }
  return out;
}

void Fauna::rouse(const std::string& species) {
  for (Bird& b : birds_) {
    if (species != kSpecies[b.sp].name) continue;
    if ((b.role == R::Flush || b.role == R::Wade) && b.state == 0) {
      b.state = 1, b.t = 0;
      b.heading = flat(add(b.c, {r(-0.5f, 0.5f), 0, r(-0.5f, 0.5f)}));
      b.b = b.heading;
      b.flapping = true;
      startled(b);
    } else if (b.role == R::Cross && b.state <= 1) {
      b.state = 2, b.t = 0;
      b.heading = flat(sub(b.b, b.a));
    }
  }
}

bool Fauna::startVisits(const Stage& st, Vector3 cam, Vector3 fwd) {
  visitBirds_.clear(), visitFlies_.clear();
  // The place's small birds (the songbirds and finches, its little game
  // birds), and its butterflies.
  for (const Cast& c : kCasts) {
    if (c.biome != biome_) continue;
    const int sp = speciesIndex(c.sp);
    if (sp < 0 || !framesOf(sp).any()) continue;
    const Species& s = kSpecies[sp];
    if (s.mammal || std::strncmp(s.name, "dfly_", 5) == 0) continue;
    std::vector<int>& to = std::strncmp(s.name, "bfly_", 5) == 0 ? visitFlies_ : visitBirds_;
    if (&to == &visitBirds_ && (s.span > 0.45f || c.role == R::Soar || c.role == R::Wade)) continue;
    if (std::find(to.begin(), to.end(), sp) == to.end()) to.push_back(sp);
  }
  if (visitBirds_.empty()) {
    visits_ = false;
    return false;
  }
  visits_ = true;
  visitCam_ = cam, visitFwd_ = flat(fwd);
  visitIn_ = 0.5f;
  Event e;
  e.s = 0, e.role = R::Visit, e.fired = true, e.summoned = true, e.heard = true;
  events_.push_back(e);
  visitEv_ = int(events_.size()) - 1;
  return true;
}

int Fauna::visitors() const {
  int n = 0;
  for (const Bird& b : birds_) n += b.role == R::Visit || b.ev == visitEv_;
  return n;
}

void Fauna::visitArrive(const Stage& st) {
  const Terrain& t = *st.terrain;
  const Vector3 right{-visitFwd_.z, 0, visitFwd_.x};
  const Vector3 mid = add(visitCam_, mul(visitFwd_, 3.0f));  // (close: small birds are small)
  auto ground = [&](Vector3 p) { return Vector3{p.x, t.surfaceAt(p.x, p.z), p.z}; };
  const float side = u() < 0.5f ? -1.0f : 1.0f;
  if (!visitFlies_.empty() && u() < 0.25f) {
    // A butterfly, drifting through.
    Bird b;
    b.sp = visitFlies_[size_t(u() * float(visitFlies_.size())) % visitFlies_.size()];
    b.ev = visitEv_;
    b.role = R::Flutter;
    b.speed = kSpecies[b.sp].speed;
    b.c = add(mid, mul(right, r(-2, 2)));
    b.c.y = 0;
    b.p = add(mid, add(mul(right, side * 7), mul(visitFwd_, r(-2, 3))));
    b.p.y = insectFloor(st, b.p) + r(0.4f, 1.2f);
    b.a = b.p, b.b = right;
    birds_.push_back(b);
    return;
  }
  Bird b;
  b.sp = visitBirds_[size_t(u() * float(visitBirds_.size())) % visitBirds_.size()];
  b.ev = visitEv_;
  b.role = R::Visit;
  b.scale = r(0.92f, 1.08f);
  b.speed = std::min(kSpecies[b.sp].speed, 9.0f) * r(0.8f, 1.0f);
  b.phase = u();
  // In from off to one side (out of the picture), to a place on the ground
  // in front of the camera, or straight across now and then.
  const float depth = r(-1.0f, 1.5f);
  b.a = add(mid, add(mul(right, side * r(9, 13)), mul(visitFwd_, depth + r(-2, 2))));
  b.a.y = t.surfaceAt(b.a.x, b.a.z) + r(0.3f, 1.3f);
  b.c = add(mid, add(mul(right, -side * r(9, 13)), mul(visitFwd_, depth + r(-2, 2))));
  b.c.y = t.surfaceAt(b.c.x, b.c.z) + r(0.3f, 1.3f);
  const bool lands = framesOf(b.sp).stand.vertexCount > 0 && u() < 0.85f;
  // (Mostly on the trail itself, where the grass doesn't hide them.)
  Vector3 spot = ground(add(mid, add(mul(right, r(-1.1f, 1.1f)), mul(visitFwd_, depth))));
  if (spot.y < t.waterY + 0.05f) spot = Vector3{spot.x, t.waterY + 0.3f, spot.z};
  b.b = lands ? spot : b.c;
  b.off.x = lands ? r(3, 9) : 0;  // how long it stays
  b.p = b.a;
  b.heading = flat(sub(b.b, b.a));
  b.state = 0;
  birds_.push_back(b);
}

bool Fauna::summon(const Stage& st, const std::string& species, float s, Vector3 eye, bool* fired) {
  if (fired) *fired = false;
  if (!ready_ || !gFaunaOn) return false;
  for (const Bird& b : birds_)
    if (species == kSpecies[b.sp].name && b.state != 9) return true;
  if (herds_.has(species)) return true;
  int best = -1;
  float bestD = 1e30f;
  for (size_t i = 0; i < events_.size(); i++) {
    const Event& e = events_[i];
    if (species != kSpecies[e.sp].name) continue;
    const float d = e.s >= s - 20 ? e.s - s : 1e4f + (s - e.s);  // (ahead first)
    if (d < bestD) bestD = d, best = int(i);
  }
  if (best < 0) return false;
  // Afresh: as if never met (a warm-up ride may have put it up already).
  Event& e = events_[size_t(best)];
  birds_.erase(std::remove_if(birds_.begin(), birds_.end(), [&](const Bird& b) { return b.ev == best; }), birds_.end());
  herds_.drop(best);
  e.summoned = true, e.alarmed = false, e.heard = false;
  fire(st, best, eye);
  if (fired) *fired = true;
  return true;
}

std::vector<Fauna::Grazing> Fauna::grazing() const {
  std::vector<Grazing> out;
  for (const Grazer& g : grazers_) out.push_back({g.p, {std::cos(g.yaw), 0, -std::sin(g.yaw)}, g.pose, g.cow});
  return out;
}

void Fauna::fire(const Stage& st, int ei, Vector3 eye) {
  Event& e = events_[size_t(ei)];
  e.fired = true;
  std::mt19937 local(e.seed);
  auto ur = [&](float a, float b) { return a + (b - a) * std::uniform_real_distribution<float>(0, 1)(local); };
  const Species& sp = kSpecies[e.sp];
  const RoadPoint rp = st.road.at(e.s);
  const Vector3 side = mul(rp.right, float(e.side));
  (void)eye;
  auto make = [&](FaunaRole role) {
    Bird b;
    b.sp = e.sp;
    b.ev = ei;
    b.role = role;
    b.phase = ur(0, 1);
    b.scale = ur(0.92f, 1.08f);
    b.speed = sp.speed * ur(0.9f, 1.1f);
    return b;
  };
  switch (e.role) {
    case R::Soar: {
      // A thermal off to one side, over open ground: the birds in it at
      // different heights and radii, turning the same way.
      const Vector3 c0 = add(rp.pos, mul(side, ur(35, 160)));
      const float g = ground(st, c0);
      const float dir = ur(0, 1) < 0.5f ? 1.0f : -1.0f;
      const bool gull = std::strstr(sp.name, "gull") != nullptr;
      for (int i = 0; i < e.count; i++) {
        Bird b = make(R::Soar);
        b.c = {c0.x + ur(-12, 12), 0, c0.z + ur(-12, 12)};
        b.alt = g + (gull ? ur(12, 45) : ur(35, 110)) + float(i) * ur(6, 14);
        b.r = ur(22, 55) * (sp.span > 1.9f ? 1.3f : 1.0f);
        b.w = dir * b.speed / b.r;
        b.ang = ur(0, 2 * kPi);
        b.flapping = false;
        b.flapFor = ur(4, 14);
        birds_.push_back(b);
      }
      break;
    }
    case R::Flock: {
      // Over the line, across it at an angle, from one side to the other.
      const Vector3 x = add(rp.pos, mul(rp.forward, ur(20, 120)));
      const float g = ground(st, x);
      const float ang = ur(-0.7f, 0.7f);
      Vector3 dir = add(mul(side, -std::cos(ang)), mul(rp.forward, std::sin(ang)));
      dir = flat(dir);
      const float h = std::strstr(sp.name, "macaw") ? ur(28, 45) : ur(12, 38);
      const float back = ur(90, 150);
      const Vector3 start = {x.x - dir.x * back, g + h, x.z - dir.z * back};
      const float speed = sp.speed * ur(0.9f, 1.1f);
      const float spread = 3.0f + std::sqrt(float(e.count)) * 3.0f;
      for (int i = 0; i < e.count; i++) {
        Bird b = make(R::Flock);
        b.speed = speed * ur(0.97f, 1.03f);
        b.off = {ur(-spread, spread), ur(-spread * 0.35f, spread * 0.35f), ur(-spread, spread)};
        if (e.count == 2 && i == 1) b.off = {ur(-2.5f, -1.5f), ur(-0.3f, 0.3f), ur(1.2f, 2.0f)};  // a pair, side by side
        b.a = start;
        b.b = dir;
        b.p = add(start, b.off);
        b.v = mul(dir, b.speed);
        b.alt = h;
        b.flapping = true;
        b.flapFor = ur(1, 4);
        birds_.push_back(b);
      }
      break;
    }
    case R::Cross: {
      // Out of the hedge or the trees on one side, low across the line
      // ahead, into cover on the other. Now and then one is on the trail
      // itself first, and goes up as the rider comes.
      for (int i = 0; i < e.count; i++) {
        Bird b = make(R::Cross);
        const bool onTrail = ur(0, 1) < 0.35f && framesOf(e.sp).stand.vertexCount > 0;
        const float along = e.s + float(i) * ur(0.5f, 2.5f);
        const RoadPoint q = st.road.at(along);
        b.a = add(q.pos, mul(side, onTrail ? ur(-0.6f, 1.2f) : ur(3, 7)));
        b.a.y = ground(st, b.a) + (onTrail ? 0.0f : ur(0.8f, 2.2f));
        const RoadPoint q2 = st.road.at(along + ur(2, 12));
        b.b = add(q2.pos, mul(side, -ur(6, 14)));
        b.b.y = ground(st, b.b) + ur(0.8f, 2.5f);
        b.p = b.a;
        b.heading = flat(sub(b.b, b.a));
        b.state = onTrail ? 0 : 1;  // 0: on the ground, waiting; 1: about to go
        b.r = ur(6, 16);            // how near the rider comes before it goes
        b.t = 0;
        b.alt = float(i) * ur(0.1f, 0.4f);  // (a delay, for the second of a pair)
        birds_.push_back(b);
      }
      break;
    }
    case R::Flush:
    case R::Wade: {
      const bool wade = e.role == R::Wade;
      Vector3 at = add(rp.pos, mul(side, ur(4, 14)));
      if (wade) {
        // Out from the line to the water's edge: the last dry place.
        const Terrain& t = *st.terrain;
        Vector3 last = add(rp.pos, mul(side, 4));
        for (float o = 4; o < 70; o += 1.5f) {
          const Vector3 q = add(rp.pos, mul(side, o));
          float wy = -1e9f;
          const bool water = t.channelAt(q.x, q.z, &wy) > 0.95f || t.surfaceAt(q.x, q.z) < t.waterY - 0.05f;
          if (water) break;
          last = q;
        }
        at = last;
      }
      const bool inTrees = std::strcmp(sp.name, "woodpigeon") == 0 || std::strcmp(sp.name, "kereru") == 0;
      for (int i = 0; i < e.count; i++) {
        Bird b = make(e.role);
        b.a = {at.x + ur(-3, 3) * (i ? 1.0f : 0.0f), 0, at.z + ur(-3, 3) * (i ? 1.0f : 0.0f)};
        b.a.y = ground(st, b.a) + (inTrees ? ur(5, 11) : 0.0f);
        b.p = b.a;
        b.heading = flat({ur(-1, 1), 0, ur(-1, 1)});
        b.state = 0;
        // Herons are wary; grouse and pheasants sit tight till you're close.
        b.r = wade ? ur(30, 45) : inTrees ? ur(18, 30) : ur(9, 20);
        const bool low = std::strstr(sp.name, "grouse") || std::strstr(sp.name, "ptarmigan") || std::strstr(sp.name, "partridge") ||
                         std::strstr(sp.name, "chukar") || std::strstr(sp.name, "guineafowl");
        b.w = wade ? ur(6, 10) : inTrees ? ur(9, 16) : low ? ur(1.8f, 4) : ur(4, 8);
        b.alt = float(i) * ur(0.05f, 0.35f);  // a covey goes up bird by bird
        b.c = side;
        birds_.push_back(b);
      }
      break;
    }
    case R::Hawk: {
      // Swallows quartering a field by the line: loose loops, low down,
      // now and then across the line in front of the rider.
      const Vector3 c0 = add(rp.pos, mul(side, ur(4, 18)));
      for (int i = 0; i < e.count; i++) {
        Bird b = make(R::Hawk);
        b.c = {c0.x + ur(-8, 8), 0, c0.z + ur(-8, 8)};
        b.r = ur(10, 26);
        b.w = (ur(0, 1) < 0.5f ? 1.0f : -1.0f) * b.speed / b.r;
        b.ang = ur(0, 2 * kPi);
        b.alt = ur(0.8f, 5);
        b.off = {ur(0.45f, 0.8f), ur(0.6f, 1.4f), ur(0, 2 * kPi)};  // the loop's squash, its wobble's rate and phase
        b.flapFor = ur(0.3f, 1.2f);
        birds_.push_back(b);
      }
      break;
    }
    case R::Flutter: {
      // Butterflies about the flowers just off the line; dragonflies along
      // the water's edge (out from the line to the last dry place).
      const bool dragon = sp.name[0] == 'd';
      Vector3 home = add(rp.pos, mul(side, ur(0.8f, 3.5f)));
      if (dragon) {
        const Terrain& t = *st.terrain;
        for (float o = 2; o < 40; o += 1) {
          const Vector3 q = add(rp.pos, mul(side, o));
          float wy = -1e9f;
          if (t.channelAt(q.x, q.z, &wy) > 0.9f || t.surfaceAt(q.x, q.z) < t.waterY - 0.05f) break;
          home = q;
        }
      }
      for (int i = 0; i < e.count; i++) {
        Bird b = make(R::Flutter);
        b.c = add(add(home, mul(rp.forward, ur(-3, 6))), mul(side, ur(-0.8f, 0.8f)));
        b.c.y = 0;
        b.p = {b.c.x + ur(-1, 1), 0, b.c.z + ur(-1, 1)};
        b.alt = dragon ? ur(0.5f, 1.3f) : ur(0.3f, 1.4f);
        b.p.y = insectFloor(st, b.p) + b.alt;
        b.a = b.p;  // where it's making for
        b.b = side;
        b.flapFor = 0;
        b.state = 0;  // 0: about its business, 1: put up by the rider
        birds_.push_back(b);
      }
      break;
    }
    case R::Bolt:
    case R::Dart: {
      // On the ground off the line: deer and hares grazing out in the
      // open or at the woods' edge, a rabbit or squirrel by the trail.
      const bool dart = e.role == R::Dart;
      const bool small = sp.span < 0.7f;
      const float out0 = dart ? ur(1.2f, 4.5f) : small ? ur(9, 22) : ur(16, 42);
      const Vector3 at = add(add(rp.pos, mul(side, out0)), mul(rp.forward, ur(-4, 4)));
      // The shy ones see you further off; reindeer and warthogs are used
      // to people and go late; a squirrel sits tight till you're close.
      if (!dart && Herds::knows(sp.name)) {
        // The deer and antelope are a herd like those the scenery has.
        std::vector<Herds::Place> herd;
        const float spread = sp.span * (1.5f + 0.9f * std::sqrt(float(e.count))), heading = ur(0, 2 * kPi);
        for (int i = 0, tries = 0; i < e.count && tries < 60; tries++) {
          Vector3 p = i || tries ? Vector3{at.x + ur(-spread, spread), 0, at.z + ur(-spread, spread)} : at;
          bool room = st.terrain->roadDistAt(p.x, p.z) > st.road.width / 2 + 5 && !herdWater(st, p);
          for (const Herds::Place& o : herd) room = room && lenXZ(sub(o.p, p)) > 1.1f * sp.span;
          for (const Vector3& q : st.scenery.standing)
            if (std::fabs(q.x - p.x) + std::fabs(q.z - p.z) < 6) room = room && std::hypot(q.x - p.x, q.z - p.z) > q.y + 0.4f * sp.span;
          if (!room) continue;
          p.y = ground(st, p);
          herd.push_back({p, heading + ur(-0.9f, 0.9f), ur(0.92f, 1.08f), ur(0, 1) < 0.25f, {}});
          i++;
        }
        herds_.add(sp.name, herd, ei);
        break;
      }
      const bool tame = std::strcmp(sp.name, "reindeer") == 0 || std::strcmp(sp.name, "warthog") == 0;
      for (int i = 0; i < e.count; i++) {
        Bird b = make(e.role);
        const float spread = dart ? 1.5f : 4.0f + float(e.count);
        b.a = i ? Vector3{at.x + ur(-spread, spread), 0, at.z + ur(-spread, spread)} : at;
        b.a.y = ground(st, b.a);
        b.p = b.a;
        b.heading = flat({ur(-1, 1), 0, ur(-1, 1)});
        b.c = side;
        b.r = dart ? ur(18, 30) : tame ? ur(25, 40) : small ? ur(35, 55) : ur(60, 95);  // looks up
        b.w = dart ? ur(7, 14) : tame ? ur(12, 20) : small ? ur(14, 24) : ur(30, 48);   // goes
        b.alt = float(i) * ur(0.1f, 0.6f);
        // How far it runs before it's in cover (or out of sight).
        b.off.x = dart ? ur(4, 9) : tame ? ur(25, 45) : ur(60, 110);
        // A squirrel or coati crosses the trail to the far side half the
        // time; everything else heads away from the line.
        b.off.y = (dart && ur(0, 1) < 0.5f && !std::strstr(sp.name, "rabbit") && !std::strstr(sp.name, "marmot")) ? -1.0f : 1.0f;
        b.phase = ur(0, 1);
        b.flapping = false;
        birds_.push_back(b);
      }
      break;
    }
  }
}

// What a kind calls as it goes about (crows over, a buzzard mewing on its
// thermal): null if it's not one we have a call for.
static const char* flyingCall(const char* sp) {
  if (std::strstr(sp, "crow")) return "crow";
  if (std::strcmp(sp, "raven") == 0) return "raven";
  if (std::strcmp(sp, "buzzard") == 0) return "buzzard";
  if (std::strstr(sp, "chough")) return "chough";
  if (std::strcmp(sp, "macaw") == 0) return "macaw";
  if (std::strstr(sp, "gull")) return "gull";
  return nullptr;
}

void Fauna::startled(const Bird& b) {
  Event& e = events_[size_t(b.ev)];
  if (e.heard) return;  // (once for a covey or a herd)
  e.heard = true;
  const char* n = kSpecies[b.sp].name;
  const float rate = r(0.94f, 1.06f);
  if (std::strstr(n, "pheasant")) {
    hear("pheasant", b.p, rate);
    hear("wings", b.p, rate * 1.1f);
  } else if (std::strcmp(n, "woodpigeon") == 0 || std::strcmp(n, "kereru") == 0) {
    hear("wings", b.p, std::strcmp(n, "kereru") == 0 ? rate * 0.85f : rate);
  } else if (std::strcmp(n, "guineafowl") == 0) {
    hear("guineafowl", b.p, rate);
    hear("wings2", b.p, rate);
  } else if (std::strstr(n, "grouse") || std::strstr(n, "ptarmigan") || std::strcmp(n, "partridge") == 0 || std::strcmp(n, "chukar") == 0) {
    hear("wings2", b.p, rate * 1.15f);
  } else if (std::strstr(n, "heron")) {
    hear("heron", b.p, std::strcmp(n, "greyheron") == 0 ? rate : rate * 1.12f);
  } else if (std::strcmp(n, "blackbird") == 0) {
    hear("blackbird", b.p, rate);
  } else if (std::strcmp(n, "roedeer") == 0) {
    hear("roedeer", b.p, rate);
  }
}

void Fauna::step(const Stage& st, Bird& b, float s, float speed, Vector3 eye, float dt) {
  // Those that call as they fly: now and then, when near enough to hear.
  if (b.role == R::Soar || b.role == R::Flock) {
    if (const char* c = flyingCall(kSpecies[b.sp].name)) {
      if (b.callIn <= 0) b.callIn = r(1, 12);
      b.callIn -= dt;
      if (b.callIn <= 0) {
        b.callIn = b.role == R::Flock ? r(3, 9) * float(std::max(1, events_[size_t(b.ev)].count)) / 2.0f : r(8, 22);
        if (dist(b.p, eye) < 350) hear(c, b.p, r(0.95f, 1.05f) * (std::strcmp(kSpecies[b.sp].name, "junglecrow") == 0 ? 0.9f : 1.0f));
      }
    }
  }
  const Species& sp = kSpecies[b.sp];
  b.age += dt;
  b.t += dt;
  const Vector3 oldV = b.v;
  auto beat = [&](float rate) { b.phase = std::fmod(b.phase + rate * dt, 1.0f); };
  // Flap and glide by turns: flapFor counts down each spell.
  auto spells = [&](float flapLo, float flapHi, float glideLo, float glideHi) {
    b.flapFor -= dt;
    if (b.flapFor <= 0) {
      b.flapping = !b.flapping;
      b.flapFor = b.flapping ? r(flapLo, flapHi) : r(glideLo, glideHi);
    }
  };
  const Vector3 rider = st.road.at(s).pos;
  switch (b.role) {
    case R::Soar: {
      b.ang += b.w * dt;
      // The thermal drifts a little downwind, and the circle breathes.
      const float rr = b.r * (1.0f + 0.12f * std::sin(b.age * 0.21f + b.c.x));
      const Vector3 p{b.c.x + rr * std::cos(b.ang), b.alt + 2.5f * std::sin(b.age * 0.13f), b.c.z + rr * std::sin(b.ang)};
      b.v = mul(sub(p, b.p), 1.0f / std::max(dt, 1e-4f));
      if (b.age < dt * 1.5f) b.v = {-std::sin(b.ang) * b.w * rr, 0, std::cos(b.ang) * b.w * rr};
      b.p = p;
      spells(0.8f, 2.2f, 6, 18);  // a few beats now and then; mostly gliding
      if (b.flapping) beat(sp.beat);
      break;
    }
    case R::Flock: {
      // The flock's middle goes straight on; each bird wanders a little
      // about its place in it.
      const Vector3 dir = b.b;
      const Vector3 centre = add(b.a, mul(dir, b.speed * b.age));
      const float k = b.age * 0.7f + b.off.x;
      const Vector3 wob{std::sin(k) * 1.5f, std::sin(k * 1.7f) * 0.8f, std::cos(k * 1.3f) * 1.5f};
      const Vector3 p = add(add(centre, b.off), wob);
      b.v = b.age < dt * 1.5f ? mul(dir, b.speed) : mul(sub(p, b.p), 1.0f / std::max(dt, 1e-4f));
      b.p = p;
      spells(1.5f, 4.0f, 0.6f, 2.0f);
      if (b.flapping) beat(sp.beat);
      break;
    }
    case R::Cross: {
      const float ahead = lenXZ(sub(b.a, rider));
      if (b.state <= 1) {
        // Waiting: on the trail (hopping round) or hidden in the cover.
        if (ahead < b.r) {
          b.state = 2, b.t = -b.alt;
          startled(b);
          b.heading = flat(sub(b.b, b.a));
        }
        b.v = {0, 0, 0};
        break;
      }
      if (b.t < 0) break;  // (the second of a pair, a moment later)
      // Bounding: a few quick beats rising, then wings shut, dropping.
      const Vector3 to = sub(b.b, b.p);
      const float d = std::sqrt(to.x * to.x + to.y * to.y + to.z * to.z);
      if (d < 0.6f) {
        b.state = 9;  // into cover: gone
        break;
      }
      const float cyc = std::fmod(b.t * 2.6f, 1.0f);
      b.flapping = cyc < 0.55f || b.t < 0.35f;
      const Vector3 dir = mul(to, 1.0f / d);
      float sp2 = std::min(b.speed, 2.0f + b.t * 12);  // off the mark
      b.v = mul(dir, sp2);
      b.v.y += b.flapping ? 0.9f : -1.0f;
      if (b.state == 2 && b.t < 0.4f) b.v.y += 2.0f;  // up off the ground
      b.p = add(b.p, mul(b.v, dt));
      const float gy = ground(st, b.p) + 0.25f;
      if (b.p.y < gy) b.p.y = gy;
      if (b.flapping) beat(sp.beat);
      break;
    }
    case R::Flush:
    case R::Wade: {
      const bool wade = b.role == R::Wade;
      if (b.state == 0) {
        b.v = {0, 0, 0};
        const float d = lenXZ(sub(b.a, rider));
        if (d < b.r || (d < b.r * 1.5f && speed > 9)) {  // (sooner for a fast rider)
          b.state = 1, b.t = -b.alt;
          startled(b);
          // Away from the rider: off the line on its own side, and on.
          const RoadPoint q = st.road.at(s);
          Vector3 away = add(mul(b.c, 1.0f), mul(q.forward, r(0.2f, 0.9f)));
          away = add(away, {r(-0.3f, 0.3f), 0, r(-0.3f, 0.3f)});
          b.heading = flat(away);
          b.b = b.heading;
          b.flapping = true;
        }
        break;
      }
      if (b.t < 0) break;
      // Up: game birds whirr steeply up and away, then glide on bowed
      // wings with bursts of beats; a heron labours up slowly.
      // Each holds its own height over the land (b.w): grouse and
      // partridges skim low over the heather, pheasants go higher, pigeons
      // and herons higher still.
      const float climbFor = wade ? 3.0f : 1.4f;
      const float over = b.p.y - ground(st, b.p);
      const float maxUp = b.t < climbFor ? (wade ? 2.2f : 4.5f) * (1 - b.t / climbFor) + 0.8f : 1.2f;
      const float rise = std::clamp((b.w - over) * 1.2f, -1.5f, maxUp);
      const float v = std::min(b.speed, (wade ? 1.5f : 3.0f) + b.t * (wade ? 2.5f : 7.0f));
      b.v = add(mul(b.b, v), {0, rise, 0});
      // Curve a little as they go.
      const float turn = 0.15f * std::sin(b.t * 0.6f + float(b.sp));
      b.b = flat(add(b.b, mul(Vector3{-b.b.z, 0, b.b.x}, turn * dt)));
      b.p = add(b.p, mul(b.v, dt));
      const float gy = ground(st, b.p) + 0.5f;
      if (b.p.y < gy) b.p.y = gy;
      if (wade) {
        b.flapping = true;
      } else if (b.t < climbFor + 0.6f) {
        b.flapping = true;
      } else {
        spells(0.5f, 1.0f, 1.2f, 2.5f);
      }
      if (b.flapping) beat(sp.beat);
      if (lenXZ(sub(b.p, b.a)) > 160 || b.t > 25) b.state = 9;
      break;
    }
    case R::Hawk: {
      b.ang += b.w * dt;
      const float sq = b.off.x;
      const float wob = std::sin(b.age * b.off.y + b.off.z);
      const Vector3 p{b.c.x + b.r * std::cos(b.ang), 0, b.c.z + b.r * sq * std::sin(b.ang + 0.4f * wob)};
      const float h = ground(st, p) + b.alt + 1.5f * wob;
      const Vector3 q{p.x, h, p.z};
      b.v = b.age < dt * 1.5f ? Vector3{-std::sin(b.ang) * b.r * b.w, 0, std::cos(b.ang) * b.r * b.w * sq}
                              : mul(sub(q, b.p), 1.0f / std::max(dt, 1e-4f));
      b.p = q;
      spells(0.3f, 0.9f, 0.3f, 1.1f);
      if (b.flapping) beat(sp.beat);
      break;
    }
    case R::Bolt:
    case R::Dart: {
      const float d = lenXZ(sub(b.a, rider));
      if (b.state <= 1) {
        b.v = {0, 0, 0};
        if (b.state == 0 && (d < b.r || events_[size_t(b.ev)].alarmed)) b.state = 1, b.t = 0;
        if (b.state == 1) {
          // Head up, turned to look at the rider.
          const Vector3 to = flat(sub(rider, b.p));
          b.heading = flat(add(b.heading, mul(to, std::min(1.0f, dt * 2.5f))));
          Event& herd = events_[size_t(b.ev)];
          if (d < b.w || (d < b.w * 1.4f && speed > 9) || (b.t > 14 && speed > 1) || herd.alarmed) {
            herd.alarmed = true;
            b.state = 2, b.t = -b.alt;
            startled(b);
            const RoadPoint q = st.road.at(s);
            Vector3 away = add(mul(b.c, b.off.y), mul(q.forward, r(-0.4f, 0.7f)));
            b.b = flat(away);
          }
        }
        break;
      }
      if (b.t < 0) break;
      // Off: up to speed in a second or so, following the land, swerving a
      // little (a hare jinks), then gone into cover or out of sight.
      const float v = std::min(b.speed, 1.5f + b.t * b.speed * 1.2f);
      const float jink = sp.span < 0.7f ? 0.9f * std::sin(b.t * 5.0f + float(b.ev)) : 0.15f * std::sin(b.t * 1.3f);
      const Vector3 dir = flat(add(b.b, mul(Vector3{-b.b.z, 0, b.b.x}, jink)));
      Vector3 np = add(b.p, mul(dir, v * dt));
      {
        // Not into the water (a lake, a river, a brook's channel): turn along it.
        const Terrain& t = *st.terrain;
        float wy = -1e9f;
        if (t.surfaceAt(np.x, np.z) < t.waterY - 0.05f || t.channelAt(np.x, np.z, &wy) > 0.9f) {
          b.b = flat(add(Vector3{-b.b.z, 0, b.b.x}, mul(b.b, -0.3f)));
          np = b.p;
        }
      }
      np.y = ground(st, np);
      b.v = mul(sub(np, b.p), 1.0f / std::max(dt, 1e-4f));
      b.p = np;
      b.heading = dir;
      b.flapping = true;
      beat(sp.beat * std::max(0.5f, v / b.speed));
      if (lenXZ(sub(b.p, b.a)) > b.off.x || b.t > 20) b.state = 9;
      break;
    }
    case R::Visit: {
      if (b.state == 1) {
        // On the ground: pecking, now and then a hop and a turn, each hop
        // a quick little arc (b.a to b.b, turning from yaw b.r to b.w) over
        // a few frames.
        b.v = {0, 0, 0};
        constexpr float kHop = 0.16f;
        if (b.off.y > 0) {
          b.off.y = std::max(0.0f, b.off.y - dt);
          const float k = 1 - b.off.y / kHop;
          b.p = add(b.a, mul(sub(b.b, b.a), k));
          b.p.y += 4 * k * (1 - k) * 0.05f;
          const float yaw = b.r + std::remainder(b.w - b.r, 2 * kPi) * std::min(1.0f, k * 1.5f);
          b.heading = {std::cos(yaw), 0, std::sin(yaw)};
        }
        b.flapFor -= dt;
        if (b.flapFor <= 0 && b.off.y <= 0) {
          b.flapFor = r(0.35f, 1.2f);
          b.r = std::atan2(b.heading.z, b.heading.x);
          b.w = b.r + r(-1.2f, 1.2f);
          Vector3 q = add(b.p, mul(Vector3{std::cos(b.w), 0, std::sin(b.w)}, r(0.05f, 0.2f)));
          q.y = ground(st, q);
          if (q.y > st.terrain->waterY + 0.05f) {
            b.a = b.p, b.b = q, b.off.y = kHop;
          }
        }
        if (b.t > b.off.x && b.off.y <= 0) {
          b.state = 2, b.t = 0;
          b.b = b.c;
          b.heading = flat(sub(b.b, b.p));
        }
        break;
      }
      // Flying in or off: bounding, a few quick beats then wings shut.
      const Vector3 to = sub(b.b, b.p);
      const float d = std::sqrt(to.x * to.x + to.y * to.y + to.z * to.z);
      if (d < 0.25f) {
        if (b.state == 0 && b.off.x > 0) {
          b.state = 1, b.t = 0, b.p = b.b, b.flapFor = r(0.2f, 0.8f);
        } else {
          b.state = 9;
        }
        break;
      }
      const float cyc = std::fmod(b.age * 2.6f, 1.0f);
      b.flapping = cyc < 0.6f || d < 1.2f;
      // Slowing to land; off the mark when it goes.
      float v = std::min(b.speed, (b.state == 0 && b.off.x > 0) ? 1.0f + d * 1.6f : b.speed);
      if (b.state == 2) v = std::min(v, 1.5f + b.t * 10);
      v = std::min(v, 6.0f);  // (unhurried: in the picture a while)
      b.v = mul(to, v / d);
      if (d > 1.5f) b.v.y += b.flapping ? 0.4f : -0.4f;
      b.p = add(b.p, mul(b.v, dt));
      const float gy = ground(st, b.p) + 0.05f;
      if (b.p.y < gy) b.p.y = gy;
      if (b.flapping) beat(sp.beat);
      if (b.age > 30) b.state = 9;
      break;
    }
    case R::Flutter: {
      const bool dragon = sp.name[0] == 'd';
      const float d = dist(b.p, add(rider, {0, 1.0f, 0}));
      if (b.state == 0 && d < (dragon ? 4.5f : 3.0f)) {
        // Put up by the bike: up and away from it, then back to it.
        b.state = 1, b.t = 0;
        Vector3 away = sub(b.p, rider);
        away.y = 0;
        away = flat(away);
        if (lenXZ(away) < 0.1f) away = b.b;
        b.a = add(b.p, add(mul(away, dragon ? 6.0f : 2.5f), Vector3{0, dragon ? 0.6f : 1.6f, 0}));
        b.flapFor = dragon ? 0.6f : 1.2f;
      }
      if (b.state == 1 && b.t > 3) b.state = 0;
      if (b.ev == visitEv_ && b.age > 10 && b.state == 0) {
        // (A visitor: drifting on, out of the picture, then let go.)
        b.c = add(visitCam_, add(mul(Vector3{-visitFwd_.z, 0, visitFwd_.x}, 18.0f * (b.sp % 2 ? 1.0f : -1.0f)), mul(visitFwd_, 6)));
        b.c.y = 0;
        if (b.age > 28) b.state = 9;
      }
      b.flapFor -= dt;
      const float floor = insectFloor(st, b.p);
      if (b.flapFor <= 0 && b.state == 0) {
        // Somewhere new to make for, near its patch: a butterfly every
        // half second or so (its jerky, wandering flight); a dragonfly
        // hovers, then darts a few metres to its next hover.
        const float reach = dragon ? 5.0f : 2.0f;
        Vector3 q = {b.p.x + r(-reach, reach), 0, b.p.z + r(-reach, reach)};
        // (Held near its patch: back toward it the further it's strayed.)
        const Vector3 home = sub(b.c, Vector3{b.p.x, 0, b.p.z});
        const float stray = lenXZ(home);
        if (stray > (dragon ? 7.0f : 4.0f)) q = add(Vector3{b.p.x, 0, b.p.z}, mul(home, 0.5f));
        q.y = insectFloor(st, q) + (dragon ? r(0.4f, 1.4f) : r(0.15f, 1.6f));
        b.a = q;
        b.flapFor = dragon ? r(0.8f, 2.5f) : r(0.3f, 0.9f);
        b.t = 0;
      }
      const Vector3 to = sub(b.a, b.p);
      const float l = std::sqrt(to.x * to.x + to.y * to.y + to.z * to.z);
      Vector3 want{0, 0, 0};
      if (dragon) {
        // Fast to the point and stop dead.
        const float v = std::min(b.speed * (b.state ? 1.5f : 1.0f), l * 6);
        if (l > 0.02f) want = mul(to, v / l);
        b.v = add(b.v, mul(sub(want, b.v), std::min(1.0f, dt * 12)));
        b.flapping = true;
        beat(sp.beat);
      } else {
        // Toward it, bobbing with each beat, and lurching side to side.
        const float v = std::min(b.speed * (b.state ? 1.6f : 1.0f), l * 3 + 0.3f);
        if (l > 0.02f) want = mul(to, v / l);
        const float k = b.age * 7.0f + b.phase;
        want = add(want, Vector3{std::sin(k * 1.3f) * 0.6f, std::sin(k * 2.9f) * 0.7f, std::cos(k * 1.1f) * 0.6f});
        b.v = add(b.v, mul(sub(want, b.v), std::min(1.0f, dt * 5)));
        // A few beats, a moment's glide, by turns.
        b.off.x -= dt;
        if (b.off.x <= 0) {
          b.flapping = !b.flapping;
          b.off.x = b.flapping ? r(0.3f, 1.0f) : r(0.1f, 0.35f);
        }
        if (b.flapping) beat(sp.beat);
      }
      b.p = add(b.p, mul(b.v, dt));
      if (b.p.y < floor + 0.1f) b.p.y = floor + 0.1f, b.v.y = std::max(b.v.y, 0.0f);
      if (lenXZ(b.v) > 0.2f) b.heading = flat(b.v);
      break;
    }
  }
  // Bank into turns: the turn rate of the heading, as a level turn wants.
  const float h0 = std::atan2(oldV.z, oldV.x), h1 = std::atan2(b.v.z, b.v.x);
  float dh = h1 - h0;
  while (dh > kPi) dh -= 2 * kPi;
  while (dh < -kPi) dh += 2 * kPi;
  if (sp.mammal || b.role == R::Flutter) {
    b.roll = 0;
  } else if (lenXZ(oldV) > 0.5f && lenXZ(b.v) > 0.5f && dt > 0) {
    // (atan2(z, x) turning + is to the right, seen from above, in this
    // world: +Y up, so x to z is clockwise looking down.)
    const float rate = dh / dt;
    const float want = std::clamp(std::atan(lenXZ(b.v) * rate / kG), -0.9f, 0.9f);
    b.roll += (want - b.roll) * std::min(1.0f, dt * 4);
  } else {
    b.roll *= std::max(0.0f, 1 - dt * 3);
  }
}

void Fauna::stepGrazer(const Stage& st, Grazer& g, Vector3 rider, float dt) {
  const Terrain& t = *st.terrain;
  const float d = lenXZ(sub(g.p, rider));
  // The rider near: heads up, and turned (slowly) to watch them by (but
  // those lying down stay as they are).
  const bool near = d < (g.cow ? 45.0f : 35.0f);
  if (near && !g.watching && g.pose != 2) {
    g.watching = true;
    g.pose = 1;
    g.next = r(0.3f, 1.5f);  // (a moment before it turns)
  }
  if (g.watching) {
    if (g.next <= 0) g.want = std::atan2(-(rider.z - g.p.z), rider.x - g.p.x);
    if (!near && d > 60) g.watching = false, g.next = r(2, 8);
  }
  g.next -= dt;
  if (!g.watching && g.next <= 0 && g.pose != 2) {
    // Grazing on: a few steps on (a cow walks; a sheep just shifts round),
    // a while standing chewing, back to grazing.
    const float k = u();
    if (g.pose == 3) {
      g.pose = 0, g.next = r(5, 16);
    } else if (g.pose == 0 && g.cow && k < 0.5f) {
      g.pose = 3, g.next = r(1.5f, 4);
      g.want = g.yaw + r(-0.6f, 0.6f);
    } else if (g.pose == 0 && k < 0.75f) {
      g.want = g.yaw + r(-0.7f, 0.7f), g.next = r(4, 12);
    } else if (g.pose == 0) {
      g.pose = 1, g.next = r(4, 14);
    } else {
      g.pose = 0, g.next = r(5, 16);
    }
  }
  float dy = std::remainder(g.want - g.yaw, 2 * kPi);
  const float turn = (g.watching ? 0.9f : 0.5f) * dt;
  g.yaw += std::clamp(dy, -turn, turn);
  if (g.pose == 3) {
    // A slow amble, along the slope; never onto the line, nor into water.
    const Vector3 f{std::cos(g.yaw), 0, -std::sin(g.yaw)};
    Vector3 np = add(g.p, mul(f, 0.45f * dt));
    float wy = -1e9f;
    const float hw = st.road.width / 2;
    if (t.roadDistAt(np.x, np.z) < hw + 5 || t.surfaceAt(np.x, np.z) < t.waterY + 0.1f || t.channelAt(np.x, np.z, &wy) > 0.3f ||
        t.normalAt(np.x, np.z).y < 0.85f) {
      g.want = g.yaw + kPi * 0.6f;
      g.pose = 1, g.next = r(2, 5);
    } else {
      np.y = t.surfaceAt(np.x, np.z);
      g.p = np;
    }
  }
}

void Fauna::update(const Stage& st, float s, float speed, Vector3 eye, float dt) {
  for (Mill& m : mills_) m.turn = std::fmod(m.turn + 0.75f * dt, 6.2832f);  // (seven turns a minute)
  if (!ready_ || !gFaunaOn) return;
  if (visits_) {
    visitIn_ -= dt;
    if (visitIn_ <= 0 && visitors() < 10) {
      visitArrive(st);
      visitIn_ = r(0.3f, 1.2f);
    }
  }
  {
    const Vector3 rider = st.road.at(s).pos;
    for (Grazer& g : grazers_)
      if (lenXZ(sub(g.p, eye)) < 300) stepGrazer(st, g, rider, dt);
    herds_.update(st, rider, speed, eye, dt);
    for (const auto& [kind, p] : herds_.takeStarted())
      if (kind == "roedeer") hear("roedeer", p, r(0.94f, 1.06f));
  }
  // Bring to life what the rider is coming up to.
  for (size_t i = 0; i < events_.size(); i++) {
    Event& e = events_[i];
    if (e.fired) continue;
    if (e.s - s > 450) break;  // (sorted: the rest are further on than any role wakes)
    if (e.s - s > wakeAhead(e.role)) continue;
    if (s - e.s > 30) {
      e.fired = true;  // passed (a jump along the line)
      continue;
    }
    fire(st, int(i), eye);
  }
  for (size_t i = 0; i < events_.size(); i++)  // (an encounter's herd, once well behind)
    if (events_[i].role == R::Bolt && events_[i].fired && !events_[i].summoned && s - events_[i].s > 160 && s - events_[i].s < 400) herds_.drop(int(i));
  for (Bird& b : birds_) step(st, b, s, speed, eye, dt);
  // Let go what's done, or far behind or away.
  birds_.erase(std::remove_if(birds_.begin(), birds_.end(),
                              [&](const Bird& b) {
                                if (b.state == 9) return true;
                                if (events_[size_t(b.ev)].summoned) return false;
                                const float behind = s - events_[size_t(b.ev)].s;
                                const float d = dist(b.p, eye);
                                if (b.role == R::Soar) return behind > 450 || d > 900;
                                if (b.role == R::Flock) return b.age > 60 || (b.age > 8 && d > 450);
                                if (b.role == R::Flutter) return behind > 40;
                                return behind > 120 || d > 400;
                              }),
               birds_.end());
}

void Fauna::warm(const Stage& st, float s, Vector3 eye) {
  // A few seconds of it, the rider standing at s (shots, the probe).
  for (int i = 0; i < 24; i++) update(st, s, 0, eye, 0.125f);
}

void Fauna::draw(SceneSink& out, bool shadow, Vector3 eye, const Matrix& camViewProj) const {
  for (const Mill& m : mills_) {
    const float d = dist(m.hub, eye), k = 5.5f * m.scale;
    if (d > 1500 || (shadow && d > 90)) continue;
    const Mesh& mesh = gSails[d < 45 ? 0 : d < 160 ? 1 : 2];
    if (!mesh.vertexCount) continue;
    if (!shadow && !boxInView({{m.hub.x - k, m.hub.y - k, m.hub.z - k}, {m.hub.x + k, m.hub.y + k, m.hub.z + k}}, camViewProj)) continue;
    // (The hub's shaft is the model's +z: turned about it first, then to the way the mill faces.)
    Matrix t = MatrixMultiply(MatrixScale(m.scale, m.scale, m.scale), MatrixRotateZ(m.turn));
    t = MatrixMultiply(t, MatrixMultiply(MatrixRotateY(m.yaw), MatrixTranslate(m.hub.x, m.hub.y, m.hub.z)));
    out.draw(mesh, t);
  }
  if (!gFaunaOn) return;
  for (const Grazer& g : grazers_) {
    const float d = dist(g.p, eye);
    if (shadow && d > 90) continue;
    const StockModel& m = gStock[size_t(g.model)];
    const Mesh* mesh = d > 120 && m.far[g.pose].vertexCount ? &m.far[g.pose] : &m.pose[g.pose];
    if (!mesh->vertexCount) mesh = &m.pose[0];
    if (!mesh->vertexCount) continue;
    if (!shadow) {
      const float k = g.cow ? 1.6f : 1.0f;
      BoundingBox box{{g.p.x - k, g.p.y, g.p.z - k}, {g.p.x + k, g.p.y + 2 * k, g.p.z + k}};
      if (!boxInView(box, camViewProj)) continue;
    }
    out.draw(*mesh, orient(g.p, {std::cos(g.yaw), 0, -std::sin(g.yaw)}, 0, g.scale));
  }
  herds_.draw(out, shadow, eye, camViewProj);
  for (const Bird& b : birds_) {
    const Species& sp = kSpecies[b.sp];
    const Frames& f = gFrames.at(b.sp);
    const float d = dist(b.p, eye);
    // Past where it would be a pixel or two: not worth a draw. Shadows
    // only near the camera (the near shadow maps).
    if (d > std::min(900.0f, sp.span * 420)) continue;
    if (shadow && d > 70) continue;
    if (!shadow) {
      const float k = sp.span;
      BoundingBox box{{b.p.x - k, b.p.y - k, b.p.z - k}, {b.p.x + k, b.p.y + k, b.p.z + k}};
      if (!boxInView(box, camViewProj)) continue;
    }
    if (sp.mammal) {
      // Grazing, then head up looking, then running (a stride's frames).
      const Mesh* m = nullptr;
      if (b.state == 0) m = f.graze.vertexCount ? &f.graze : f.sit.vertexCount ? &f.sit : &f.alert;
      else if (b.state == 1 || b.t < 0) m = f.alert.vertexCount ? &f.alert : f.sit.vertexCount ? &f.sit : &f.graze;
      else m = &f.flap[size_t(std::min(int(f.flap.size()) - 1, int(b.phase * float(f.flap.size()))))];
      if (!m || m->vertexCount == 0) continue;
      Vector3 fwd = b.heading;
      if (b.state == 2 && b.t >= 0 && lenXZ(b.v) > 0.3f) {
        // Nose with the slope it runs on, a little (not the jolts).
        fwd = flat(b.v);
        fwd.y = std::clamp(b.v.y / lenXZ(b.v), -0.5f, 0.5f) * 0.7f;
      }
      out.draw(*m, orient(b.p, fwd, 0, b.scale));
      continue;
    }
    if (b.role == R::Flutter) {
      // Wings by the beat; gliding, a butterfly's held out flat.
      const int n = int(f.flap.size());
      if (n == 0) continue;
      const int i = b.flapping ? std::min(n - 1, int(b.phase * float(n))) : std::min(n - 1, 2);
      out.draw(f.flap[size_t(i)], orient(b.p, b.heading, 0, b.scale));
      continue;
    }
    const bool still = (b.role == R::Visit && b.state == 1) || (b.role == R::Cross && b.state <= 1) || ((b.role == R::Flush || b.role == R::Wade) && b.state == 0);
    const Mesh* m = nullptr;
    Vector3 fwd = b.heading;
    float roll = 0;
    if (still) {
      if (b.role == R::Cross && b.state == 1) continue;  // hidden in the cover
      m = f.stand.vertexCount ? &f.stand : nullptr;
      if (!m) continue;
    } else {
      if (b.flapping || (!f.glide.vertexCount && !f.fold.vertexCount)) {
        const int n = int(f.flap.size());
        m = &f.flap[size_t(std::min(n - 1, int(b.phase * float(n))))];
      } else if (b.role == R::Cross && f.fold.vertexCount) {
        m = &f.fold;
      } else {
        m = f.glide.vertexCount ? &f.glide : &f.fold;
      }
      const float l = std::sqrt(b.v.x * b.v.x + b.v.y * b.v.y + b.v.z * b.v.z);
      if (l > 0.2f) {
        fwd = mul(b.v, 1.0f / l);
        // (Not nose up into a climb as steep as the path: a bird climbs
        // flapping, its body flatter than its track.)
        fwd.y *= 0.5f;
      }
      roll = b.roll;
    }
    if (!m || m->vertexCount == 0) continue;
    out.draw(*m, orient(b.p, fwd, roll, b.scale));
  }
}

#include "meshes.h"
#include "walls.h"
#include "load_log.h"

#include <map>

#include <algorithm>
#include <thread>
#include <future>
#include <atomic>
#include <mutex>
#include <array>
#include <set>
#include <unordered_set>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#include "material.h"
#include "paths.h"
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

Color shade(Color c, float f) {
  auto ch = [f](unsigned char v) { return (unsigned char)std::clamp(int(std::lround(v * f)), 0, 255); };
  return {ch(c.r), ch(c.g), ch(c.b), c.a};
}

bool boxInView(const BoundingBox& b, const Matrix& m, float pad) {
  // Clip-space corners; the box is out only if all eight are beyond one
  // of the six planes.
  int out[6] = {0, 0, 0, 0, 0, 0};
  for (int i = 0; i < 8; i++) {
    float x = (i & 1) ? b.max.x + pad : b.min.x - pad, y = (i & 2) ? b.max.y + pad : b.min.y - pad,
          z = (i & 4) ? b.max.z + pad : b.min.z - pad;
    float cx = m.m0 * x + m.m4 * y + m.m8 * z + m.m12, cy = m.m1 * x + m.m5 * y + m.m9 * z + m.m13,
          cz = m.m2 * x + m.m6 * y + m.m10 * z + m.m14, cw = m.m3 * x + m.m7 * y + m.m11 * z + m.m15;
    out[0] += cx < -cw, out[1] += cx > cw, out[2] += cy < -cw, out[3] += cy > cw, out[4] += cz < -cw, out[5] += cz > cw;
  }
  for (int k : out)
    if (k == 8) return false;
  return true;
}

static void grow(BoundingBox& b, const Soup& s) {
  for (auto& p : s.pos) {
    b.min = Vector3Min(b.min, p);
    b.max = Vector3Max(b.max, p);
  }
}

void Soup::append(const Soup& s, Matrix m, float tint, bool sway, uint8_t material) {
  if (material || !s.mat.empty() || !mat.empty()) {
    mat.resize(pos.size(), 0);
    if (material) mat.insert(mat.end(), s.pos.size(), material);
    else if (s.mat.size() == s.pos.size()) mat.insert(mat.end(), s.mat.begin(), s.mat.end());
    else mat.insert(mat.end(), s.pos.size(), uint8_t(0));
  }
  if (!s.blend.empty() || !blend.empty()) {
    blend.resize(pos.size(), 0);
    if (s.blend.size() == s.pos.size()) blend.insert(blend.end(), s.blend.begin(), s.blend.end());
    else blend.insert(blend.end(), s.pos.size(), uint16_t(0));
  }
  // A textured model's normals (turned with it) and texture coordinates.
  const bool withNrm = s.nrm.size() == s.pos.size() && !s.uv.empty(), withUv = s.uv.size() == s.pos.size();
  if (withNrm || !nrm.empty()) {
    nrm.resize(pos.size(), Vector3{0, 0, 0});
    Matrix turn = m;
    turn.m12 = turn.m13 = turn.m14 = 0;
    for (size_t i = 0; i < s.pos.size(); i++)
      nrm.push_back(withNrm ? Vector3Normalize(Vector3Transform(s.nrm[i], turn)) : Vector3{0, 0, 0});
  }
  if (withUv || !uv.empty()) {
    uv.resize(pos.size(), Vector2{0, 0});
    if (withUv) uv.insert(uv.end(), s.uv.begin(), s.uv.end());
    else uv.insert(uv.end(), s.pos.size(), Vector2{0, 0});
  }
  // (Grown by doubling, not to the exact size: a tile takes thousands of
  // models, and an exact reserve copied the whole tile again for each one,
  // over half of a dense stage's build time.)
  auto grow = [](auto& v, size_t more) {
    if (v.size() + more > v.capacity()) v.reserve(std::max(v.size() + more, 2 * v.capacity()));
  };
  grow(pos, s.pos.size());
  grow(col, s.col.size());
  // How much each vertex sways: a plant from 0.8 m up, all of it above 5 m.
  // A tall tree (Andy, 2026-12-08, of Rotorua's 60 m redwoods: "unless it
  // was a hurricane... their trunks are massive") stands still in the trunk,
  // only its crown moving, more towards the top and less than a bush's.
  float top = 0;
  if (sway)
    for (const Vector3& v : s.pos) top = std::max(top, v.y);
  const bool tall = top > 12;
  for (size_t i = 0; i < s.pos.size(); i++) {
    pos.push_back(Vector3Transform(s.pos[i], m));
    Color c = tint == 1.0f ? s.col[i] : shade(s.col[i], tint);
    if (sway) {
      const float y = s.pos[i].y;
      const int k = tall ? int(110 * std::clamp((y - 0.5f * top) / (0.5f * top), 0.0f, 1.0f)) : std::clamp(int((y - 0.8f) * 45), 0, 200);
      c.a = (unsigned char)(255 - k);
    }
    col.push_back(c);
  }
}

namespace {
struct Part {
  Soup full, far, farFoliage;
  float size = 0;
  float reach = 0;  // the furthest any of it is from its origin, sideways
  std::vector<Vector3> base;  // partBase
  float height = 0;
  // A mammal's pose (isPose): read when it is first asked for, not with the rest at the start.
  bool pose = false;
  std::vector<char> glb;  // (its file, where they came in the pack)
};
std::map<std::string, Part> gParts;
std::atomic<bool> gPartsLoaded{false};  // gParts is filled in, all of it
// The live mammals' poses (fauna.cpp): some 20 a kind and dozens of kinds, of
// which a stage has a few. As triangles in memory all of them came to 70 MB,
// and to a second or two of making far stand-ins nothing uses.
bool isPose(const std::string& name) { return name.rfind("mam_", 0) == 0; }
std::mutex gPoseM;
}

namespace {
// The Xbox package's models in one file (assets/models/models.pack, every
// .glb one after another, and models.idx: a line "name size" each, in the
// same order; CMakeLists.txt makes them). The console's hard disk took
// seconds over the 547 little files read on every core at once; one file
// read straight through takes a fraction of that. Without a pack (Linux,
// the tests, the desktop host) the models are read one file at a time.
struct ModelPack {
  std::vector<char> bytes;
  std::map<std::string, std::pair<size_t, size_t>> at;  // name: offset, size
};
ModelPack gPack;

bool readPack(const std::string& dir) {
  std::ifstream idx(dir + "/models.idx");
  std::ifstream bin(dir + "/models.pack", std::ios::binary);
  if (!idx || !bin) return false;
  bin.seekg(0, std::ios::end);
  const size_t total = size_t(bin.tellg());
  bin.seekg(0);
  gPack.bytes.resize(total);
  if (!bin.read(gPack.bytes.data(), std::streamsize(total))) return false;
  std::string name;
  size_t size = 0, offset = 0;
  while (idx >> name >> size) {
    gPack.at[name] = {offset, size};
    offset += size;
  }
  if (offset != total) {  // (a pack out of step with its index: use neither)
    gPack = ModelPack{};
    return false;
  }
  return true;
}
}  // namespace

// The leaves' own colour (sRGB) of the textured plants, for their far
// stand-ins: their vertices carry the whole atlas's mean, bark included.
static bool leafColour(const std::string& name, Color* out) {
  static const std::pair<const char*, unsigned> table[] = {
      {"juniper_", 0x5f6a45}, {"pinyon_", 0x44532f}, {"pine_", 0x3c5233}, {"sage_", 0x8a9378},   {"yucca_", 0x8d9a55},
      {"rabbitbrush_", 0xa8a04a}, {"bush_", 0x4d6a36}, {"scrub_", 0x7a7d52}, {"cactus_", 0x5f7a48}, {"flowers_", 0x6f8a45},
      {"tree_", 0x47692c},
      {"birch_2", 0x6a8e32}, {"birch_3", 0x6a8e32},  // (the Fjords' birches in summer leaf, before the Autumn woods' yellow ones)
      {"birch_", 0xd9ac2e},
      // The Autumn woods (tools/plants/build_autumn.py): russet oak, copper beech, yellow field maple, hornbeam half green yet.
      {"autumn_0", 0x95692a}, {"autumn_1", 0xb87826}, {"autumn_2", 0xd0a336}, {"autumn_3", 0xa79634},
      {"bracken_", 0x9d6e2d}, {"lupin_", 0x666678},
      // tools/plants/build_more.py: the cherries in blossom, the Moor's heather in flower, Tuscany's and Provence's trees.
      {"sakura_", 0xdec0cb}, {"heather_", 0x816b6e}, {"cypress_", 0x31482b}, {"olive_", 0x737d66}, {"stonepine_", 0x48542d},
      // tools/plants/build_japan.py: the Cherry blossom valley's bamboo, cedars and azaleas (magenta, pink) in flower.
      {"bamboo_", 0x617b32}, {"cedar_", 0x364b2a}, {"azalea_0", 0x735d38}, {"azalea_1", 0x6d5d4b}, {"azalea_2", 0x556135},
      // tools/plants/build_tropic.py: coconut and date palms, tree ferns, the Rainforest's ground ferns (arching, bird's-nest).
      {"palm_", 0x5c722a}, {"datepalm_", 0x687753}, {"treefern_", 0x486c26}, {"junglefern_0", 0x486c26}, {"junglefern_1", 0x5d8a2d},
      // tools/plants/build_wild.py: the Savanna's umbrella thorns and tall grass; the Rainforest's canopy trees (glossy leaves,
      // a Cecropia's pale hands, big dark ovals) and kapoks.
      {"acacia_", 0x5a6532}, {"savgrass_", 0xbc9b53}, {"jungle_0", 0x445d27}, {"jungle_1", 0x8ca170}, {"jungle_2", 0x385838}, {"kapok_", 0x587c39},
      // tools/plants/build_rainforest.py: the Rainforest's understorey: heliconias, elephant ears and Calatheas, seedlings,
      // slender palms, lianas (bark and leaf together), the buttressed giant's crown, mossy fallen trunks.
      {"heliconia_", 0x467127}, {"heliconiageo_", 0x578134}, {"earleafgeo_", 0x5e9045}, {"bigleaf_0", 0x3e6928}, {"bigleaf_1", 0x597e3d}, {"seedlings_", 0x446826}, {"rfpalm_", 0x2e541f},
      {"liana_", 0x575234}, {"rfgiant_", 0x34511f}, {"rflog_", 0x4c5429},
      // tools/plants/build_waterside.py: the water's edge: reeds in plume, tussock sedge and soft rush, bulrushes.
      {"reeds_", 0x797f4d}, {"sedge_0", 0x666f3a}, {"sedge_1", 0x5a6839}, {"cattail_", 0x647d48},
      // tools/plants/build_last.py: the Winter's spruces under snow, as they look from afar: the dark of the
      // needles more than the snow on them (paler, the far stand-ins read as grey shapes floating on the snow).
      {"snowpine_", 0x5b6763},
      // The Moor's hawthorns in leaf and haw; the hibiscus (red, yellow).
      {"hawthorn_", 0x4c4d24}, {"hibiscus_0", 0x514922}, {"hibiscus_1", 0x535d24},
      // Marram, the Desert dunes' grass, Provence's poppies in their grass, the fly agarics (cap and stem together).
      {"marram", 0x98986e}, {"dunegrass_", 0xbbab71}, {"poppy_", 0x717533}, {"toadstool", 0xc88f7e},
      // tools/plants/build_provence.py: the rows of lavender in flower (the greyed violet of the spikes over the grey-green of
      // the leaves, as a row looks from far off) and of vines.
      {"lavender", 0x77717e}, {"vines", 0x5e7c37},
      // tools/plants/build_coast.py: the Cornish cliff tops' gorse (in full flower, with a scatter of flowers) and thrift.
      {"gorse_0", 0x7b7021}, {"gorse_1", 0x4b5423}, {"thrift_", 0x5a673d},
      // tools/plants/build_savanna.py: the Savanna's bushed grassland: thorn bushes, whistling thorns (leaf, thorns and
      // galls together), the candelabra euphorbia's arms, the fever tree's leaf, red oat grass in the dry season,
      // Sansevieria, and the termite mounds' red earth.
      {"thornbush_", 0x6f7543}, {"whistling_", 0x7f8261}, {"euphorbia_", 0x4b6636}, {"fevertree_", 0x657535}, {"redoat_", 0xb47d47},
      {"sansevieria_", 0x45562e}, {"termite_", 0xc36b3b},
      // tools/plants/build_spring.py: the Spring woods: oak, beech, field maple and hornbeam in first leaf, bluebells
      // (bells and leaves together), ramsons, cow parsley, hawthorn in blossom.
      {"gavilan_", 0x57772b}, {"virola_", 0x364a24}, {"ceiba_", 0x45652e}, {"almendro_", 0x2e4621},  // (build_rftrees.py)
      {"oak_", 0x898f34}, {"beech_", 0x8fab3a}, {"hornbeam_", 0x749445}, {"maple_", 0x7d9b39}, {"silverbirch_", 0x799438},  // (build_oak.py, build_woodtrees.py)
      // The same trees in autumn (build_oak.py autumn colours, build_woodtrees.py autumn colours): each tree its own,
      // since the three habits of a species have turned differently far.
      {"oakau_0", 0x796b2c}, {"oakau_1", 0x84682c}, {"oakau_2", 0x696b2b}, {"beechau_0", 0xaa712c}, {"beechau_1", 0xa37f2d}, {"beechau_2", 0x918a2f},
      {"hornbeamau_0", 0x9e9636}, {"hornbeamau_1", 0x809035}, {"hornbeamau_2", 0xb59b36},
      {"mapleau_0", 0x9fa335}, {"mapleau_1", 0xcfb339}, {"mapleau_2", 0xbdad38},
      {"silverbirchau_0", 0xb48f2c}, {"silverbirchau_1", 0xa7932f}, {"silverbirchau_2", 0x959432},
      {"spring_0", 0x949d36}, {"spring_1", 0x96b839}, {"spring_2", 0x81a83a}, {"spring_3", 0x789e46},
      {"bluebell_", 0x52657f}, {"ramsons_", 0x496f43}, {"cowparsley_", 0x89a378}, {"mayblossom_", 0xbcc1aa},
      // tools/plants/build_woodfloor.py: the woodland floor: drifts of fallen leaves (autumn's copper and russet,
      // spring's bleached grey-brown), dead branches, fallen trunks (bark and moss together), male ferns, sulphur tuft.
      {"litter_0", 0x9a6f33}, {"litter_1", 0x936d34}, {"litter_2", 0xa06e31}, {"litter_3", 0x675642}, {"litter_4", 0x665745},
      {"branch_", 0x6b6652}, {"deadlog_", 0x5f603e}, {"fallen_0", 0x65523b}, {"fallen_1", 0x393021}, {"oldstump_", 0x5c4d39}, {"trailroots_", 0x2e281e}, {"malefern_", 0x618f31}, {"fungi_", 0xdeb54b},
      // tools/plants/build_lapland.py: the Winter's Lapland: narrow spruces and Scots pines under snow (as they look
      // from afar: the dark of the needles, as snowpine_), the fell tops' crown-snow-loaded spruces and the buried
      // young ones (white), leafless mountain birches (grey twig mass), a silver kelo snag, willow twigs in the snow.
      {"lapspruce_", 0x56625f}, {"lappine_", 0x5f6655}, {"tykky_", 0xdfe4ec}, {"tykkygeo_", 0xc9d0d6}, {"buriedgeo_", 0xdfe4ec}, {"buried_", 0xdfe4ec},
      {"fellbirch_", 0x9c9a96}, {"kelo_", 0x8d8c8b}, {"twigs_0", 0x8a5e50}, {"twigs_1", 0x7d6a60},
      // tools/plants/build_rotorua.py: the Volcano stage as Rotorua: coast redwoods and radiata pines, silver ferns,
      // wheki and mamaku tree ferns, kanuka and the geothermal ground's stunted kanuka (grey-green), crown ferns and
      // tangle fern (yellow-green), mud pools (grey mud in a pale crust).
      {"redwood_", 0x314626}, {"radpine_", 0x2d3b23}, {"ponga_", 0x375625}, {"wheki_", 0x2e471f}, {"mamaku_", 0x355724},
      {"kanuka_", 0x70764d}, {"geokanuka_", 0x737756}, {"crownfern_", 0x546f28}, {"tanglefern_", 0x777b32}, {"mudpot_", 0xa19b8e},
      // ... and its trees at their real size (tools/plants/build_rotorua_trees.py colours): coast redwood, radiata pine, kanuka.
      {"sequoia_", 0x2f4726}, {"radiata_", 0x334428}, {"kunzea_", 0x6c704a},
      // The Alpine stage's trees at their real size (tools/plants/build_alpine_trees.py colours): Norway spruce, European
      // larch in summer leaf, Swiss stone pine (arolla).
      {"spruce_", 0x354824}, {"larch_", 0x6d8139}, {"arolla_", 0x526b3c},
      // The Fjords stage's trees at their real size (tools/plants/build_fjord_trees.py colours): downy birch, Scots pine
      // (as it grows in Norway), rowan.
      {"downybirch_", 0x56762f}, {"nordpine_", 0x556441}, {"rowan_", 0x5a7a31},
      // The Lapland (Winter) stage's trees at their real size (tools/plants/build_lapland_trees.py colours): the northern
      // spruce under its snow, Scots pine in winter, the leafless mountain birch in hoar frost. Pale: snow and dark leaf.
      {"snowspruce_", 0xc7cfd7}, {"snowscots_", 0xa0a8ac}, {"mtnbirch_", 0xc2c1c7},
      // The Dunes stage's pines at their real size (tools/plants/build_dunes_trees.py colours): the plantations' black
      // pine (Corsican/Austrian: very dark, no blue in it) and the open dunes' Scots pine (the Fjords' nordpine atlas).
      {"corsican_", 0x2a3a21}, {"dunescots_", 0x556442},
      // The Cherry blossom valley's trees at their real size (tools/plants/build_sakura_trees.py colours): the
      // Somei-yoshino cherry in full bloom (nearly white with a pink flush) and the plantations' sugi (dark green).
      {"yoshino_", 0xd9c7c8}, {"sugi_", 0x3d4d22},
      // The Tuscan hills' and Provence's trees at their real size (tools/plants/build_med_trees.py colours): the
      // groves' olive (grey-green, silvery beneath), the Italian cypress (dark, dull green) and the stone pine.
      {"olivetree_", 0x616b53}, {"ccypress_", 0x28371b}, {"umbrella_", 0x3d5020},
      // The Savanna's thorn trees at their real size (tools/plants/build_savanna_trees.py colours): the umbrella thorn
      // (grey-green to olive) and the fever tree (a fresher, yellower green).
      {"tortilis_", 0x565c3d}, {"yfever_", 0x7b8b41},
      // The Red rock canyon's trees at their real size (tools/plants/build_canyon_trees.py colours): the Utah juniper
      // (a dull yellowish olive) and the two-needle pinyon (dark to mid green).
      {"osteo_", 0x71743f}, {"edulis_", 0x3a4525},
      // The British stages' common hawthorn at its real size (tools/plants/build_hawthorn_trees.py colours): dark to
      // mid green.
      {"thorn_", 0x4b5a24},
      // The shrubs in the round bush's place (tools/plants/build_shrubs.py colours).
      {"bramble_", 0x43532c}, {"hollybush_", 0x293b20}, {"greywillow_", 0x5e674e}, {"greenalder_", 0x44542d}, {"mugo_", 0x364327},
      {"mastic_", 0x3c442b}, {"camellia_", 0x2d4322}, {"manuka_", 0x434a30}, {"miconia_", 0x435b32},
      // tools/plants/build_schoorl.py: the Dunes stage as the Schoorlse Duinen: black pines (very dark), Scots pines
      // (blue-green), dead pines standing (bleached grey), young pines, sea buckthorn (silvery, in berry), creeping
      // willow (silver-grey-green), crowberry (near black-green), a pine's bared roots (weathered grey).
      {"blackpine_", 0x212c1d}, {"scotspine_", 0x3a4536}, {"deadpine_", 0x928e87}, {"youngpine_", 0x2a3d24},
      {"seabuckthorn_", 0x7b7c5f}, {"creepwillow_", 0x70795b}, {"crowberry_", 0x2f351c}, {"rootplate_", 0x70675e}};
  for (auto& [prefix, rgb] : table)
    if (name.rfind(prefix, 0) == 0) {
      *out = {(unsigned char)(rgb >> 16), (unsigned char)(rgb >> 8), (unsigned char)rgb, 255};
      return true;
    }
  return false;
}

static void loadAllParts();
static Soup readPart(const std::string& name);

void preloadPartsAsync() {
  std::thread([] {
    try {
      preloadParts();
    } catch (const std::exception&) {
      // (preloadParts on the main thread tries again, and reports it.)
    }
  }).detach();
}

void preloadParts() {
  // Once: the parts are shared by every stage, and a stage being built
  // ahead on another thread (buildStageAsync) reads them while the next
  // demo starts. Loading them over again freed the soups under that
  // thread's feet (a use-after-free, the game test's rare crash).
  static std::once_flag once;
  std::call_once(once, [] {
    LoadTimer t("scenery models");
    loadAllParts();
  });
}

// A model loaded and measured: its far stand-ins, size, reach and feet.
static void measurePart(Part& p, const std::string& name);
static void fillPart(Part& p, const std::string& name) {
  p.full = readPart(name);
  measurePart(p, name);
}
static void measurePart(Part& p, const std::string& name) {
  p.far = simplify(p.full, kFarKeep);
  Color leaf;
  p.farFoliage = foliageStandIn(p.full, leafColour(name, &leaf) ? &leaf : nullptr);
  if (p.farFoliage.pos.size() >= p.far.pos.size()) p.farFoliage = p.far;
  BoundingBox b{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
  grow(b, p.full);
  Vector3 e = Vector3Subtract(b.max, b.min);
  p.size = std::max({e.x, e.y, e.z});
  p.height = e.y;
  // (Only up to a rider's shoulders: a tree's crown may hang over the trail.)
  float lo = b.min.y;
  for (const Vector3& v : p.full.pos)
    if (v.y < lo + 1.5f) p.reach = std::max(p.reach, std::hypot(v.x, v.z));
  // Its feet: in each of 8 directions, the furthest-out of its lowest
  // vertices (within a band at the bottom), so a bush's spread or a
  // rock's underside, a tree's trunk.
  const float band = std::max(0.03f, std::min(0.25f, 0.12f * e.y));
  Vector3 best[8];
  float far[8];
  for (int i = 0; i < 8; i++) far[i] = -1;
  for (const Vector3& v : p.full.pos) {
    if (v.y > lo + band) continue;
    float r = std::hypot(v.x, v.z);
    int i = r < 1e-4f ? 0 : int(std::floor((std::atan2(v.z, v.x) + 3.14159265f) / 6.2831853f * 8)) & 7;
    if (r > far[i]) far[i] = r, best[i] = v;
  }
  for (int i = 0; i < 8; i++)
    if (far[i] >= 0) p.base.push_back(best[i]);
}

static void loadAllParts() {
  loadImpostors(materialsRoot());
  // Every model in assets/models: the scenery of all the biomes.
  std::string dir = dataRoot() + "/assets/models";
  std::vector<std::string> names;
  if (readPack(dir)) {
    for (auto& kv : gPack.at) names.push_back(kv.first);
    loadMark("model pack read");
  } else {
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec))
      if (e.path().extension() == ".glb") names.push_back(e.path().stem().string());
  }
  std::sort(names.begin(), names.end());
  // Each model on its own, so on every core at once (the map's entries made
  // first: filling them in then touches nothing shared). Load time is the
  // one time nothing else wants the CPU.
  names.erase(std::remove_if(names.begin(), names.end(), [](const std::string& n) {
    if (!isPose(n)) return false;
    Part& p = gParts[n];
    p.pose = true;
    auto it = gPack.at.find(n);
    if (it != gPack.at.end()) p.glb.assign(gPack.bytes.begin() + long(it->second.first), gPack.bytes.begin() + long(it->second.first + it->second.second));
    return true;
  }), names.end());
  std::vector<Part*> slots;
  for (const std::string& name : names) slots.push_back(&gParts[name]);
  std::atomic<size_t> nextPart{0};
  auto worker = [&] {
    for (size_t i; (i = nextPart++) < names.size();) fillPart(*slots[i], names[i]);
  };
  std::vector<std::future<void>> pool;
  for (int k = 1; k < std::max(1, int(std::thread::hardware_concurrency())); k++)
    pool.push_back(std::async(std::launch::async, worker));
  worker();
  for (auto& f : pool) f.get();  // (and a worker's exception rethrown here)
  // The dry-stone walls' stones, made here rather than in Blender (walls.h).
  {
    std::vector<std::pair<std::string, Soup>> stones;
    wallStoneParts(stones);
    for (auto& [name, soup] : stones) {
      Part& p = gParts[name];
      p.full = std::move(soup);
      measurePart(p, name);
    }
  }

  // A textured house's far stand-in is its "_far" twin (tools/buildings):
  // simplify() tells a model's pieces apart by their colours, and a
  // textured one has only its atlas's mean, so it would come out a blob.
  // (So is the baobab's: it is nearly all trunk, which a stand-in in its leaves' colour would not be.
  // And the Cornish engine house's and hedge's: tools/buildings/build_coast_buildings.py. And the animals'
  // (tools/animals): a few hundred triangles of the beast's own shape and coat.)
  // (A house with a "_mid" twin, drawn in levels: the twin stands in for it far off just the same.)
  // (A house's numbered variants too: "cottage_2" and "cottage_2_mid" take "cottage_2_far".)
  for (auto& [name, part] : gParts) {
    if (name.size() > 4 && name.compare(name.size() - 4, 4, "_far") == 0) continue;
    bool house = false;
    for (const char* h : {"chalet", "adobe", "cabin", "cottage", "croft", "fjordhouse_", "farmhouse", "mas_", "minka_", "villa", "dunehouse", "lighthouse", "beachhut_", "pagoda", "temple", "longhouse", "rondavel", "baobab", "enginehouse", "cornish_hedge"})
      if (name.rfind(h, 0) == 0) house = true;
    if (!house) continue;
    const bool mid = name.size() > 4 && name.compare(name.size() - 4, 4, "_mid") == 0;
    auto twin = gParts.find((mid ? name.substr(0, name.size() - 4) : name) + "_far");
    if (twin != gParts.end()) part.far = part.farFoliage = twin->second.full;
  }
  for (auto& [name, p] : gParts)
    for (const char* beast : {"cow_", "sheep_", "blackface_", "deer_", "sika_", "marmot_", "camel_", "zebra_", "gazelle_", "giraffe_", "elephant_", "reindeer_"})
      if (name.rfind(beast, 0) == 0 && name.find("_far") == std::string::npos) {
        auto twin = gParts.find(name + "_far");
        if (twin != gParts.end()) p.far = p.farFoliage = twin->second.full;
      }

  // A textured plant's "_far" twin (tools/plants) is a few crossed cards
  // cut out by its atlas. Made over again into a blob of one colour, the
  // cards came out as flat slabs standing on the hills (the snow spruces'
  // grey ones in Winter). Far off, the twin takes the full plant's own
  // blob instead, which has the plant's shape (and costs no more).
  for (auto& [name, p] : gParts) {
    if (name.size() < 4 || name.compare(name.size() - 4, 4, "_far") != 0 || p.full.uv.empty()) continue;
    // (Plants only: a boulder's far twin is smooth with uvs too, and is its own stand-in.)
    if (p.full.mat.empty() || !isPlantMaterial(p.full.mat[0])) continue;
    auto full = gParts.find(name.substr(0, name.size() - 4));
    if (full == gParts.end() || full->second.full.uv.empty()) continue;
    p.far = full->second.far, p.farFoliage = full->second.farFoliage;
  }
  gPack = ModelPack{};  // (all in gParts now)
  gPartsLoaded = true;
}

namespace {
std::map<std::string, Impostor> gImpostors;
}

bool loadImpostors(const std::string& dir) {
  gImpostors.clear();
  std::error_code ec;
  if (!std::filesystem::exists(dir + "/impostor_albedo.dds", ec) || !std::filesystem::exists(dir + "/impostor_normal.dds", ec))
    return false;
  std::ifstream in(dir + "/impostors.json");
  if (!in) return false;
  try {
    nlohmann::json j = nlohmann::json::parse(in);
    for (auto& [name, v] : j.at("models").items()) {
      Impostor imp;
      imp.layer = v.at("layer").get<int>();
      imp.centre = {v.at("centre")[0].get<float>(), v.at("centre")[1].get<float>(), v.at("centre")[2].get<float>()};
      imp.size = v.at("size").get<float>();
      imp.translucency = v.value("translucency", 0.0f);
      if (v.contains("outline"))
        for (auto& q : v.at("outline")) imp.outline.push_back({q[0].get<float>(), q[1].get<float>()});
      if (imp.outline.size() < 3) imp.outline = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
      gImpostors[name] = imp;
    }
  } catch (const std::exception&) {
    gImpostors.clear();
    return false;
  }
  return !gImpostors.empty();
}

const Impostor* impostorFor(const std::string& name) {
  auto it = gImpostors.find(name);
  if (it == gImpostors.end() && name.size() > 4 && name.compare(name.size() - 4, 4, "_far") == 0)
    it = gImpostors.find(name.substr(0, name.size() - 4));
  return it == gImpostors.end() ? nullptr : &it->second;
}

void appendImpostor(Soup& s, const Impostor& imp, Matrix m, float tint) {
  // (A tree drawn taller than it is wide: the square between the two.)
  const float scale = std::sqrt(std::sqrt(m.m0 * m.m0 + m.m1 * m.m1 + m.m2 * m.m2) * std::sqrt(m.m4 * m.m4 + m.m5 * m.m5 + m.m6 * m.m6));
  const float side = imp.size * scale;
  const float yaw = std::atan2(-m.m2, m.m0);  // MatrixRotateY's angle: its +X turned to (cos, 0, -sin)
  const Vector3 c = Vector3Transform(imp.centre, m);
  const Color k = shade(Color{200, 200, 200, 255}, tint);
  const Vector3 n{side, float(imp.layer) + std::clamp(imp.translucency, 0.0f, 0.99f), yaw};
  auto corner = [&](Vector2 t) { return Vector3{c.x + (t.x - 0.5f) * side, c.y + (0.5f - t.y) * side, c.z}; };
  static const std::vector<Vector2> square = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
  const std::vector<Vector2>& o = imp.outline.size() >= 3 ? imp.outline : square;
  const Vector3 nn[3] = {n, n, n};
  for (size_t i = 1; i + 1 < o.size(); i++) {  // a fan (it's convex)
    const Vector2 t[3] = {o[0], o[i], o[i + 1]};
    const Vector3 p[3] = {corner(t[0]), corner(t[1]), corner(t[2])};
    s.tri(p, nn, t, k, kImpostorMaterial);
  }
}

bool hasPart(const std::string& name) { return gParts.count(name) > 0; }
std::vector<std::string> partNames() {
  std::vector<std::string> out;
  for (const auto& kv : gParts) out.push_back(kv.first);
  return out;
}

static const Part& findPart(const std::string& name) {
  auto it = gParts.find(name);
  if (it == gParts.end()) throw std::runtime_error("model not preloaded: " + name);
  if (it->second.pose) {
    std::lock_guard<std::mutex> l(gPoseM);
    if (it->second.full.pos.empty()) fillPart(it->second, name);
  }
  return it->second;
}
Soup poseSoup(const std::string& name) { return readPart(name); }
const Soup& part(const std::string& name) { return findPart(name).full; }
const Soup& partFar(const std::string& name, bool foliage) {
  const Part& p = findPart(name);
  return foliage ? p.farFoliage : p.far;
}
float partSize(const std::string& name) { return findPart(name).size; }
float partReach(const std::string& name) { return findPart(name).reach; }
const std::vector<Vector3>& partBase(const std::string& name) { return findPart(name).base; }
float partHeight(const std::string& name) { return findPart(name).height; }

void recolour(Soup& s, Color from, Color to) {
  for (auto& c : s.col)
    if (std::abs(c.r - from.r) < 8 && std::abs(c.g - from.g) < 8 && std::abs(c.b - from.b) < 8) c = {to.r, to.g, to.b, c.a};
}

Mesh Soup::upload() const { return upload(0, pos.size()); }

namespace {
// The soup's vertices [from, from + count) as a Mesh reading them in place
// (arrays the soup lacks filled in from `t`, which must outlive the mesh).
struct ViewTemps {
  std::vector<unsigned char> white, noMat;
  std::vector<unsigned short> noBlend;
  std::vector<Vector2> noUv;
};
Mesh soupView(const Soup& s, size_t from, size_t count, ViewTemps& t) {
  Mesh m{};
  from = std::min(from, s.pos.size());
  count = std::min(count, s.pos.size() - from);
  m.vertexCount = int(count);
  m.triangleCount = m.vertexCount / 3;
  if (!count) return m;
  m.vertices = (float*)(s.pos.data() + from);
  if (s.col.size() >= from + count) {
    m.colors = (unsigned char*)(s.col.data() + from);
  } else {
    t.white.assign(count * 4, 255);
    m.colors = t.white.data();
  }
  if (s.nrm.size() == s.pos.size()) m.normals = (float*)(s.nrm.data() + from);
  if (!s.mat.empty()) {
    if (s.mat.size() >= from + count) {
      m.materials = (unsigned char*)(s.mat.data() + from);
    } else {
      t.noMat.assign(count, 0);
      if (s.mat.size() > from) std::copy(s.mat.begin() + long(from), s.mat.end(), t.noMat.begin());
      m.materials = t.noMat.data();
    }
  }
  if (!s.blend.empty()) {
    if (s.blend.size() >= from + count) {
      m.blends = (unsigned short*)(s.blend.data() + from);
    } else {
      t.noBlend.assign(count, 0);
      if (s.blend.size() > from) std::copy(s.blend.begin() + long(from), s.blend.end(), t.noBlend.begin());
      m.blends = t.noBlend.data();
    }
  }
  if (!s.uv.empty()) {
    if (s.uv.size() >= from + count) {
      m.texcoords = (float*)(s.uv.data() + from);
    } else {
      t.noUv.assign(count, Vector2{0, 0});
      if (s.uv.size() > from) std::copy(s.uv.begin() + long(from), s.uv.end(), t.noUv.begin());
      m.texcoords = (float*)t.noUv.data();
    }
  }
  return m;
}
}  // namespace

Mesh Soup::uploadData() const { return upload(0, pos.size(), true, false); }

Mesh Soup::upload(size_t from, size_t count, bool weld, bool materials) const {
  // The GPU copy is all that's kept: the mesh reads the soup in place for
  // the upload and holds no arrays of its own after (they were a second
  // copy in memory of everything on the GPU, never read again).
  ViewTemps t;
  Mesh m = soupView(*this, from, count, t);
  m.weld = weld;
  m.materialBytes = materials;
  if (!m.vertexCount) return m;
  UploadMesh(&m, false);
  m.vertices = m.normals = m.texcoords = nullptr;
  m.colors = m.materials = nullptr;
  m.blends = nullptr;
  return m;
}

Mesh Soup::uploadMorph(const std::vector<const Soup*>& poses, const std::vector<uint32_t>* corners) {
  std::vector<ViewTemps> t(poses.size());
  std::vector<Mesh> frames;
  for (size_t i = 0; i < poses.size(); i++) frames.push_back(soupView(*poses[i], 0, poses[i]->pos.size(), t[i]));
  return UploadMorph(frames.data(), int(frames.size()), corners ? corners->data() : nullptr, corners ? int(corners->size()) : 0);
}

bool Soup::appendTo(Mesh& out, size_t from) const {
  if (from >= pos.size()) return true;
  ViewTemps t;
  const Mesh part = soupView(*this, from, pos.size() - from, t);
  return AppendMesh(&out, part);
}

void Soup::queueUpload(Mesh& out, UploadQueue& q) const {
  q.add(long(pos.size()), [this, &out] { out = upload(); });
}

static unsigned char toSrgb(unsigned char linear) {
  float l = linear / 255.0f;
  float s = l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1 / 2.4f) - 0.055f;
  return (unsigned char)std::clamp(int(std::lround(s * 255)), 0, 255);
}


Soup loadPart(const std::string& name) {
  // Preloaded (the game's models, once preloadParts has run): a copy of
  // that, rather than reading it again (on the Xbox there is no file).
  if (gPartsLoaded.load()) {
    auto it = gParts.find(name);
    if (it != gParts.end()) return it->second.pose ? readPart(name) : it->second.full;
  }
  return readPart(name);
}

static Soup readPart(const std::string& name) {
  // Read with cgltf (built into raylib) rather than LoadModel, which
  // uploads to the GPU: this way loading needs no GL context, so it works
  // on any thread and in the tests. The same result as LoadModel: every
  // node's triangles in world space, each primitive coloured by its
  // material's base colour.
  std::string path = dataRoot() + "/assets/models/" + name + ".glb";
  cgltf_options opts{};
  cgltf_data* data = nullptr;
  const auto pose = gPartsLoaded.load() ? gParts.find(name) : gParts.end();
  auto packed = gPack.at.find(name);
  if (pose != gParts.end() && !pose->second.glb.empty()) {
    if (cgltf_parse(&opts, pose->second.glb.data(), pose->second.glb.size(), &data) != cgltf_result_success)
      throw std::runtime_error("cannot load pose " + name + " from the pack");
  } else if (packed != gPack.at.end()) {
    if (cgltf_parse(&opts, gPack.bytes.data() + packed->second.first, packed->second.second, &data) != cgltf_result_success)
      throw std::runtime_error("cannot load model " + name + " from the pack");
  } else if (cgltf_parse_file(&opts, path.c_str(), &data) != cgltf_result_success) {
    throw std::runtime_error("cannot load model " + path);
  }
  if (cgltf_load_buffers(&opts, data, path.c_str()) != cgltf_result_success) {
    cgltf_free(data);
    throw std::runtime_error("cannot load model buffers " + path);
  }
  Soup soup;
  for (cgltf_size i = 0; i < data->nodes_count; i++) {
    const cgltf_node* node = &data->nodes[i];
    if (!node->mesh) continue;
    float w[16];
    cgltf_node_transform_world(node, w);
    Matrix m{w[0], w[4], w[8], w[12], w[1], w[5], w[9], w[13], w[2], w[6], w[10], w[14], w[3], w[7], w[11], w[15]};
    for (cgltf_size p = 0; p < node->mesh->primitives_count; p++) {
      const cgltf_primitive& prim = node->mesh->primitives[p];
      if (prim.type != cgltf_primitive_type_triangles) continue;
      const cgltf_accessor *posAcc = nullptr, *nrmAcc = nullptr, *uvAcc = nullptr;
      for (cgltf_size a = 0; a < prim.attributes_count; a++) {
        const cgltf_attribute& at = prim.attributes[a];
        if (at.type == cgltf_attribute_type_position) posAcc = at.data;
        if (at.type == cgltf_attribute_type_normal) nrmAcc = at.data;
        if (at.type == cgltf_attribute_type_texcoord && at.index == 0) uvAcc = at.data;
      }
      if (!posAcc) continue;
      // A plant's material ("plant:<atlas>") is textured: its triangles keep
      // their normals and texture coordinates (core/material.h).
      const int atlas = prim.material && prim.material->name && std::strncmp(prim.material->name, "plant:", 6) == 0
                            ? plantAtlas(prim.material->name + 6)
                            : -1;
      const bool textured = atlas >= 0 && nrmAcc && uvAcc;
      // A rounded stone's material ("smooth:<what>") keeps its own normals,
      // so it shades round instead of in facets (world_ps: a photo material
      // with a normal of its own), and lies under the rock photo.
      const bool smooth = !textured && nrmAcc && prim.material && prim.material->name &&
                          std::strncmp(prim.material->name, "smooth:", 7) == 0;
      // Earth ("dirt:<what>", a log pile's bed): under the biome's dirt photo, as the trail's own.
      const bool dirt = !textured && nrmAcc && prim.material && prim.material->name &&
                        std::strncmp(prim.material->name, "dirt:", 5) == 0;
      Color c{255, 255, 255, 255};
      if (prim.material && prim.material->has_pbr_metallic_roughness) {
        const float* f = prim.material->pbr_metallic_roughness.base_color_factor;
        c = {(unsigned char)(f[0] * 255), (unsigned char)(f[1] * 255), (unsigned char)(f[2] * 255), 255};
      }
      c = {toSrgb(c.r), toSrgb(c.g), toSrgb(c.b), 255};
      // (The heather atlas was painted in full August bloom and tinted down
      // here; since 2026-12-21 it is painted as it should be seen, a dusky
      // mauve-purple of flower over dark green, so it takes its colours as
      // painted.)
      // Red oat grass is rust only in its seed heads: a field of it, in the
      // dry season, is tawny straw with a rust cast (reference photos of the
      // Mara and Laikipia), not orange.
      if (name.rfind("redoat_", 0) == 0)
        c = {c.r, (unsigned char)std::min(255.0f, c.g * 1.14f), (unsigned char)std::min(255.0f, c.b * 1.3f), 255};
      auto vert = [&](cgltf_size k) {
        float v[3] = {0, 0, 0};
        cgltf_accessor_read_float(posAcc, k, v, 3);
        return Vector3Transform({v[0], v[1], v[2]}, m);
      };
      cgltf_size n = prim.indices ? prim.indices->count : posAcc->count;
      auto idx = [&](cgltf_size k) { return prim.indices ? cgltf_accessor_read_index(prim.indices, k) : k; };
      Matrix turn = m;
      turn.m12 = turn.m13 = turn.m14 = 0;
      for (cgltf_size k = 0; k + 2 < n; k += 3) {
        if (!textured && !smooth && !dirt) {
          soup.tri(vert(idx(k)), vert(idx(k + 1)), vert(idx(k + 2)), c);
          continue;
        }
        Vector3 p[3], nn[3];
        Vector2 t[3];
        for (int j = 0; j < 3; j++) {
          cgltf_size v = idx(k + cgltf_size(j));
          p[j] = vert(v);
          float f[3] = {0, 1, 0};
          cgltf_accessor_read_float(nrmAcc, v, f, 3);
          nn[j] = Vector3Normalize(Vector3Transform({f[0], f[1], f[2]}, turn));
          t[j] = {0, 0};
          if (uvAcc) cgltf_accessor_read_float(uvAcc, v, f, 2), t[j] = {f[0], f[1]};
        }
        soup.tri(p, nn, t, c, dirt ? mat(Material::Dirt) : smooth ? mat(Material::Rock) : uint8_t(kPlantMaterial + atlas));
      }
    }
  }
  cgltf_free(data);
  return soup;
}


Soup& TiledSoup::at(Vector3 p) {
  const std::pair<int, int> key{int(std::floor(p.x / size_)), int(std::floor(p.z / size_))};
  Layers& l = tiles_[key];
  if (!ahead_.roadDist) return l.nearSoup;
  if (l.road < 0) {
    l.road = tileDist(key, ahead_.roadDist);
    l.shut = l.road > ahead_.minDist && (l.road > ahead_.maxDist || l.road > shutFrom_);
  }
  if (!l.shut) return l.nearSoup;
  if (spare_.pos.size() > 20000) spare_.pos.clear(), spare_.col.clear(), spare_.nrm.clear(), spare_.mat.clear(), spare_.uv.clear(), spare_.blend.clear();
  return spare_;
}

void TiledSoup::dropShut() {
  if (!ahead_.roadDist) return;
  // (What a tile holds only grows, so one that is over the budget now, with
  // the tiles nearer the road, is over it at the end, and so are all past it.)
  std::vector<std::pair<float, Layers*>> order;
  for (auto& [key, l] : tiles_)
    if (l.road >= 0 && !l.shut && !l.nearSoup.pos.empty()) order.push_back({l.road, &l});
  std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.first < b.first; });
  long kept = 0;
  for (auto& [d, l] : order) {
    kept += long(l->nearSoup.pos.size());
    if (d <= ahead_.minDist || (kept <= ahead_.budget && d <= shutFrom_)) continue;
    shutFrom_ = std::min(shutFrom_, d);
    l->shut = true;
    l->nearSoup = Soup{};
  }
  for (auto& [key, l] : tiles_)
    if (l.road > ahead_.minDist && l.road > shutFrom_) l.shut = true, l.nearSoup = Soup{};
}

Soup& TiledSoup::farAt(Vector3 p) {
  return tiles_[{int(std::floor(p.x / size_)), int(std::floor(p.z / size_))}].farSoup;
}

Soup& TiledSoup::impAt(Vector3 p) {
  return tiles_[{int(std::floor(p.x / size_)), int(std::floor(p.z / size_))}].impSoup;
}

std::vector<Tile> TiledSoup::upload() const {
  std::vector<Tile> out;
  UploadQueue q;
  queueUpload(out, q);
  q.run(0);
  return out;
}

namespace {
// How many Tiles a tile's layers make: one per kTilePart of full detail.
size_t partsOf(const Soup& nearSoup) {
  return std::max<size_t>(1, (nearSoup.pos.size() + kTilePart - 1) / kTilePart);
}

// Vertices [from, from + count) of the soups strung end to end, as one
// soup: the normals, materials and uvs kept (and padded) as a soup made of
// them all would have them.
Soup concatRange(const std::vector<const Soup*>& src, size_t from, size_t count) {
  Soup out;
  bool nrm = false, mat = false, uv = false, bl = false;
  for (const Soup* s : src) nrm |= !s->nrm.empty(), mat |= !s->mat.empty(), uv |= !s->uv.empty(), bl |= !s->blend.empty();
  out.pos.reserve(count), out.col.reserve(count);
  if (nrm) out.nrm.reserve(count);
  if (mat) out.mat.reserve(count);
  if (uv) out.uv.reserve(count);
  if (bl) out.blend.reserve(count);
  size_t at = 0;  // where s starts in the string
  for (const Soup* s : src) {
    const size_t n = s->pos.size();
    const size_t a = std::max(from, at), b = std::min(from + count, at + n);
    for (size_t k = a; k < b; k++) {
      const size_t v = k - at;
      out.pos.push_back(s->pos[v]);
      out.col.push_back(v < s->col.size() ? s->col[v] : Color{255, 255, 255, 255});
      if (nrm) out.nrm.push_back(v < s->nrm.size() ? s->nrm[v] : Vector3{0, 0, 0});
      if (mat) out.mat.push_back(v < s->mat.size() ? s->mat[v] : uint8_t(0));
      if (uv) out.uv.push_back(v < s->uv.size() ? s->uv[v] : Vector2{0, 0});
      if (bl) out.blend.push_back(v < s->blend.size() ? s->blend[v] : uint16_t(0));
    }
    at += n;
    if (at >= from + count) break;
  }
  return out;
}
}  // namespace

void TiledSoup::queueUpload(std::vector<Tile>& out, UploadQueue& q, bool withNear, FarGroups* groups) const {
  size_t n = 0;
  for (auto& kv : tiles_)
    if (!kv.second.empty()) n += partsOf(kv.second.nearSoup);
  Tile blank;
  blank.box = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
  blank.lod = lod_;
  out.assign(n, blank);
  size_t i = 0;
  // The far groups: which tiles' far layers go in each (map order, so the
  // same every time), the group numbered as Tile::group.
  std::map<std::pair<int, int>, std::vector<const Layers*>> members;
  std::map<std::pair<int, int>, int> groupOf;
  if (groups && lod_) {
    for (auto& kv : tiles_) {
      const Layers& l = kv.second;
      if (l.farSoup.pos.empty() && l.impSoup.pos.empty()) continue;
      auto fl = [](int a) { return a >= 0 ? a / kFarGroup : -((-a + kFarGroup - 1) / kFarGroup); };
      members[{fl(kv.first.first), fl(kv.first.second)}].push_back(&l);
    }
    int g = 0;
    for (auto& m : members) groupOf[m.first] = g++;
  }
  // A job per layer (and per part of the full detail), so each stays
  // inside a frame's upload budget.
  for (auto& kv : tiles_) {
    const Layers& l = kv.second;
    if (l.empty()) continue;
    const size_t parts = partsOf(l.nearSoup);
    Tile* first = &out[i];
    for (size_t p = 0; p < parts; p++) first[p].kx = kv.first.first, first[p].kz = kv.first.second;
    if (!groupOf.empty() && (!l.farSoup.pos.empty() || !l.impSoup.pos.empty())) {
      auto fl = [](int a) { return a >= 0 ? a / kFarGroup : -((-a + kFarGroup - 1) / kFarGroup); };
      const int g = groupOf[{fl(kv.first.first), fl(kv.first.second)}];
      for (size_t p = 0; p < parts; p++) first[p].group = g;
    }
    // The box round both layers, shared by every part, inside the tile's
    // first job: it reads every vertex (done up front for a whole stage, it
    // stalled the frame that queued the stage ahead by 100-240 ms, 0.1.290).
    auto box = [&l, first, parts] {
      BoundingBox b = first->box;
      grow(b, l.nearSoup);
      grow(b, l.farSoup);
      grow(b, l.impSoup);
      for (size_t p = 0; p < parts; p++) first[p].box = b;
    };
    const bool farJob = !l.farSoup.pos.empty() || !withNear || l.nearSoup.pos.empty();
    for (size_t p = 0; p < parts; p++) {
      Tile* t = &out[i++];
      if (l.nearSoup.pos.empty()) continue;
      t->nearSrc = &l.nearSoup;
      t->nearFrom = p * kTilePart;
      t->nearCount = std::min(kTilePart, l.nearSoup.pos.size() - t->nearFrom);
      if (withNear)
        q.add(long(t->nearCount), [t, box, withBox = p == 0 && !farJob] {
          if (withBox) box();
          t->mesh = t->nearSrc->upload(t->nearFrom, t->nearCount);
        });
    }
    if (farJob)
      q.add(long(l.farSoup.pos.size()), [&l, first, box] {
        box();
        if (!l.farSoup.pos.empty()) first->farMesh = l.farSoup.upload();
      });
    if (!l.impSoup.pos.empty())
      q.add(long(l.impSoup.pos.size()), [&l, first] { first->impMesh = l.impSoup.upload(); });
  }
  if (groupOf.empty()) return;
  // Then the groups: each layer's members strung together and sent a
  // kTilePart at a time, copied together in the job (not here: anything
  // per vertex in queueUpload runs unpaced, 0.1.290).
  FarGroups& G = *groups;
  G.parts.clear(), G.first.clear();
  Tile gblank;
  gblank.box = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
  gblank.lod = true;
  struct Job {
    std::vector<const Soup*> src;
    size_t from, count;
    bool imp;
  };
  std::vector<Job> jobs;
  for (auto& [key, ls] : members) {
    G.first.push_back(int(G.parts.size() + jobs.size()));
    for (int imp = 0; imp < 2; imp++) {
      std::vector<const Soup*> src;
      size_t n = 0;
      for (const Layers* l : ls) {
        const Soup& s = imp ? l->impSoup : l->farSoup;
        if (!s.pos.empty()) src.push_back(&s), n += s.pos.size();
      }
      for (size_t from = 0; from < n; from += kTilePart) jobs.push_back({src, from, std::min(kTilePart, n - from), imp == 1});
    }
  }
  G.first.push_back(int(jobs.size()));
  G.parts.assign(jobs.size(), gblank);
  for (size_t j = 0; j < jobs.size(); j++) {
    Tile* t = &G.parts[j];
    q.add(long(jobs[j].count), [t, job = jobs[j]] {
      Soup s = concatRange(job.src, job.from, job.count);
      grow(t->box, s);
      (job.imp ? t->impMesh : t->farMesh) = s.upload();
    });
  }
}

void unloadGroups(FarGroups& g) {
  unloadTiles(g.parts);
  g.first.clear();
}

std::vector<Tile> TiledSoup::layout() const {
  std::vector<Tile> out;
  for (auto& kv : tiles_) {
    const Layers& l = kv.second;
    if (l.empty()) continue;
    Tile t;
    t.box = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
    grow(t.box, l.nearSoup);
    grow(t.box, l.farSoup);
    grow(t.box, l.impSoup);
    t.lod = lod_;
    t.kx = kv.first.first, t.kz = kv.first.second;
    const size_t parts = partsOf(l.nearSoup);
    for (size_t p = 0; p < parts; p++) {
      Tile part = t;
      if (!l.nearSoup.pos.empty()) {
        part.nearSrc = &l.nearSoup;
        part.nearFrom = p * kTilePart;
        part.nearCount = std::min(kTilePart, l.nearSoup.pos.size() - part.nearFrom);
      }
      part.mesh.vertexCount = int(part.nearCount);
      part.farMesh.vertexCount = p == 0 ? int(l.farSoup.pos.size()) : 0;
      part.impMesh.vertexCount = p == 0 ? int(l.impSoup.pos.size()) : 0;
      out.push_back(part);
    }
  }
  return out;
}

void unloadTiles(std::vector<Tile>& tiles) {
  for (auto& t : tiles) {
    if (t.mesh.gpu) UnloadMesh(t.mesh);
    if (t.farMesh.gpu) UnloadMesh(t.farMesh);
    if (t.impMesh.gpu) UnloadMesh(t.impMesh);
  }
  tiles.clear();
}

size_t TiledSoup::nearVertexCount() const {
  size_t n = 0;
  for (auto& kv : tiles_) n += kv.second.nearSoup.pos.size();
  return n;
}

size_t TiledSoup::farVertexCount() const {
  size_t n = 0;
  for (auto& kv : tiles_) n += kv.second.farSoup.pos.size() + kv.second.impSoup.pos.size();
  return n;
}

size_t TiledSoup::vertexCount() const { return nearVertexCount() + farVertexCount(); }

static void triColours(Soup& out, const Vector3 p[3], const Color k[3]) {
  out.tri(p[0], p[1], p[2], k[0]);
  out.col[out.col.size() - 2] = k[1], out.col[out.col.size() - 1] = k[2];
}

Soup foliageStandIn(const Soup& s, const Color* leaf) {
  // Pieces by colour, with near colours (a pine's tiers, a crown's light
  // and dark sides) merged into one: trunk and crown, mostly.
  struct Piece {
    std::vector<size_t> tris;
    Color col;  // the colour of the most triangle area
    float area = 0;
    std::map<unsigned, float> byColour;
  };
  std::vector<Piece> pieces;
  for (size_t i = 0; i + 2 < s.pos.size(); i += 3) {
    Color c = s.col[i];
    float a = Vector3Length(Vector3CrossProduct(Vector3Subtract(s.pos[i + 1], s.pos[i]), Vector3Subtract(s.pos[i + 2], s.pos[i]))) / 2;
    Piece* into = nullptr;
    for (auto& p : pieces) {
      // Distance to the piece's first colour, so a piece can't drift.
      Color k = p.col;
      int d = std::abs(c.r - k.r) + std::abs(c.g - k.g) + std::abs(c.b - k.b);
      if (d < 90) into = &p;
    }
    if (!into) {
      pieces.push_back({});
      into = &pieces.back();
      into->col = c;
    }
    into->tris.push_back(i);
    into->area += a;
    into->byColour[unsigned(c.r) << 16 | unsigned(c.g) << 8 | c.b] += a;
  }
  // Thin pieces (a trunk, a stalk) are dropped, and the biggest piece
  // reaches down to the ground in their place: from where the stand-in is
  // seen, a trunk is a pixel wide, and the taper reads as one.
  BoundingBox all{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
  grow(all, s);
  float wide = std::max(all.max.x - all.min.x, all.max.z - all.min.z);
  auto boxOf = [&](const Piece& p) {
    BoundingBox b{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
    for (size_t i : p.tris)
      for (int k = 0; k < 3; k++) b.min = Vector3Min(b.min, s.pos[i + k]), b.max = Vector3Max(b.max, s.pos[i + k]);
    return b;
  };
  auto thin = [&](const Piece& p) {
    BoundingBox b = boxOf(p);
    return std::max(b.max.x - b.min.x, b.max.z - b.min.z) < 0.25f * wide;
  };
  const Piece* biggest = nullptr;
  for (auto& p : pieces)
    if (!thin(p) && (!biggest || p.area > biggest->area)) biggest = &p;
  Soup out;
  for (auto& p : pieces) {
    if (biggest && thin(p)) continue;
    unsigned best = 0;
    float most = -1;
    for (auto& [k, a] : p.byColour)
      if (a > most) most = a, best = k;
    Color c{(unsigned char)(best >> 16), (unsigned char)(best >> 8), (unsigned char)best, 255};
    // A double pyramid in the piece's box, widest where the piece is.
    BoundingBox b{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
    for (size_t i : p.tris)
      for (int k = 0; k < 3; k++) b.min = Vector3Min(b.min, s.pos[i + k]), b.max = Vector3Max(b.max, s.pos[i + k]);
    float cx = (b.min.x + b.max.x) / 2, cz = (b.min.z + b.max.z) / 2, hx = (b.max.x - b.min.x) / 2, hz = (b.max.z - b.min.z) / 2;
    float wide = -1, ye = (b.min.y + b.max.y) / 2;
    for (size_t i : p.tris)
      for (int k = 0; k < 3; k++) {
        Vector3 v = s.pos[i + k];
        float r = std::max(hx > 0 ? std::fabs(v.x - cx) / hx : 0.0f, hz > 0 ? std::fabs(v.z - cz) / hz : 0.0f);
        if (r > wide + 1e-4f) wide = r, ye = v.y;
      }
    // Not right at the bottom or top, or it's a flat cone.
    float h = b.max.y - b.min.y;
    ye = std::clamp(ye, b.min.y + 0.15f * h, b.max.y - 0.15f * h);
    // A textured plant's vertices carry its atlas's mean (bark and all):
    // its crown is given its leaves' colour instead.
    if (leaf && &p == biggest) c = *leaf;
    // A rounded crown, not a diamond: a three-point ring at its widest and
    // one higher up and narrower, turned half a step (six edges round, from
    // any side), with a point below and above;
    // lit from above by its colour (darker underneath), so it reads as a
    // mass of leaves from a distance.
    Vector3 top{cx, b.max.y, cz}, bottom{cx, &p == biggest ? all.min.y : b.min.y, cz};
    if (!leaf || &p != biggest) {
      // The low-poly models' crowns, and the smaller pieces, stay double
      // pyramids: the far layer is drawn in its thousands, and the round
      // crown's extra four triangles would put the wooded biomes a quarter
      // over its budget (lod_test). The photo-textured plants get it.
      Vector3 ring[4] = {{cx + hx, ye, cz}, {cx, ye, cz + hz}, {cx - hx, ye, cz}, {cx, ye, cz - hz}};
      for (int k = 0; k < 4; k++) {
        out.tri(top, ring[k], ring[(k + 1) % 4], c);
        out.tri(bottom, ring[(k + 1) % 4], ring[k], c);
      }
      continue;
    }
    const int N = 3;
    Vector3 r0[N], r1[N];
    const float y1 = ye + (b.max.y - ye) * 0.55f;
    for (int k = 0; k < N; k++) {
      float a0 = 6.2831853f * float(k) / N, a1 = a0 + 3.14159265f / N;
      r0[k] = {cx + hx * std::cos(a0), ye, cz + hz * std::sin(a0)};
      r1[k] = {cx + hx * 0.72f * std::cos(a1), y1, cz + hz * 0.72f * std::sin(a1)};
    }
    // Underneath, in the crown's own shade, down to the trunk's dark at
    // the ground: a pale crown (a cherry in blossom, a birch) lit evenly
    // all the way down read as a pale gem hanging over the hillside.
    const Color under = shade(c, 0.55f), mid = c, upper = shade(c, 1.12f);
    auto toward = [](unsigned char a, float b) { return (unsigned char)(0.4f * 0.22f * a + 0.6f * b); };
    const Color foot{toward(c.r, 58), toward(c.g, 46), toward(c.b, 36), 255};
    for (int k = 0; k < N; k++) {
      int k1 = (k + 1) % N;
      Vector3 bt[3] = {bottom, r0[k1], r0[k]};
      Color bc[3] = {foot, under, under};
      triColours(out, bt, bc);
      Vector3 m0[3] = {r0[k], r0[k1], r1[k]};
      Color mc0[3] = {mid, mid, upper};
      triColours(out, m0, mc0);
      Vector3 m1[3] = {r0[k1], r1[k1], r1[k]};
      Color mc1[3] = {mid, upper, upper};
      triColours(out, m1, mc1);
      Vector3 tp[3] = {r1[k], r1[k1], top};
      Color tc[3] = {upper, upper, upper};
      triColours(out, tp, tc);
    }
  }
  return out;
}

Soup simplify(const Soup& s, float keep) {
  // Group the triangles by colour: each group is one piece of the model.
  // (In colour order, as a std::map keeps them: the output's order.)
  std::map<unsigned, std::vector<size_t>> byColour;
  for (size_t i = 0; i + 2 < s.pos.size(); i += 3) {
    Color c = s.col[i];
    byColour[unsigned(c.r) << 16 | unsigned(c.g) << 8 | c.b].push_back(i);
  }
  struct Group {
    const std::vector<size_t>* tris;
    BoundingBox box;
  };
  std::vector<Group> groups;
  for (auto& [key, tris] : byColour) {
    BoundingBox b{{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}};
    for (size_t i : tris)
      for (int k = 0; k < 3; k++) b.min = Vector3Min(b.min, s.pos[i + k]), b.max = Vector3Max(b.max, s.pos[i + k]);
    groups.push_back({&tris, b});
  }
  size_t want = std::max<size_t>(1, size_t(std::lround(float(s.pos.size() / 3) * keep)));
  // Snap each piece to a grid of g cells across its own box, the finest g
  // that brings the whole model within `want` triangles. (Load time: the
  // cells are a flat array and the triangles seen a hash of their cells;
  // the same sums in the same order, so the same stand-in as ever.)
  std::vector<std::pair<Vector3, int>> cells;
  std::vector<int> cellOfCorner;
  std::unordered_set<uint64_t> seen;
  auto build = [&](int g, size_t* piecesKept) {
    Soup out;
    size_t kept = 0;
    cells.assign(size_t(g * g * g), {Vector3{0, 0, 0}, 0});
    for (const Group& grp : groups) {
      const BoundingBox& b = grp.box;
      const std::vector<size_t>& tris = *grp.tris;
      Vector3 ext = Vector3Subtract(b.max, b.min);
      auto cellOf = [&](Vector3 p) {
        auto axis = [g](float v, float lo, float e) { return e <= 1e-6f ? 0 : std::min(g - 1, int((v - lo) / e * float(g))); };
        return (axis(p.x, b.min.x, ext.x) * g + axis(p.y, b.min.y, ext.y)) * g + axis(p.z, b.min.z, ext.z);
      };
      // Each cell's vertex is the mean of the corners that fall in it.
      cellOfCorner.resize(tris.size() * 3);
      for (size_t t = 0; t < tris.size(); t++)
        for (int k = 0; k < 3; k++) {
          const int c = cellOf(s.pos[tris[t] + k]);
          cellOfCorner[t * 3 + size_t(k)] = c;
          auto& v = cells[size_t(c)];
          v.first = Vector3Add(v.first, s.pos[tris[t] + k]);
          v.second++;
        }
      auto at = [&](int c) {
        auto& v = cells[size_t(c)];
        return Vector3Scale(v.first, 1.0f / float(v.second));
      };
      seen.clear();
      const size_t before = out.pos.size();
      for (size_t t = 0; t < tris.size(); t++) {
        const int* k = &cellOfCorner[t * 3];
        if (k[0] == k[1] || k[1] == k[2] || k[0] == k[2]) continue;  // collapsed
        int sorted[3] = {k[0], k[1], k[2]};
        std::sort(sorted, sorted + 3);
        if (!seen.insert(uint64_t(sorted[0]) << 42 | uint64_t(sorted[1]) << 21 | uint64_t(sorted[2])).second) continue;  // the same triangle again
        Color c = s.col[tris[t]];
        c.a = 255;
        out.tri(at(k[0]), at(k[1]), at(k[2]), c);
      }
      if (out.pos.size() > before) kept++;
      // (Cleared for the next piece: only the cells this one touched.)
      for (int c : cellOfCorner) cells[size_t(c)] = {Vector3{0, 0, 0}, 0};
    }
    if (piecesKept) *piecesKept = kept;
    return out;
  };
  // Coarser grids until it's small enough, but never so coarse that a
  // piece vanishes altogether: then the grid before it.
  Soup best = build(12, nullptr);
  for (int g = 11; g >= 1 && best.pos.size() / 3 > want; g--) {
    size_t kept = 0;
    Soup next = build(g, &kept);
    if (kept < groups.size()) break;
    best = std::move(next);
  }
  return best;
}

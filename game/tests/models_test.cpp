// Checks on the models in assets/models, read straight from the .glb
// files (no window needed): that every model the game loads is there,
// that each stays inside its triangle budget (the game is for an Intel
// HD 4000), that the parts the game puts together still fit the numbers
// in src/rider.cpp, and that the view test used to skip tiles is sound.
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "cgltf.h"  // raylib's copy; its implementation is inside raylib
#include "meshes.h"
#include "profile.h"

namespace {
int failures = 0;
#define CHECK(cond, ...)                      \
  do {                                        \
    if (!(cond)) {                            \
      failures++;                             \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);               \
      std::printf("\n");                      \
    }                                         \
  } while (0)

struct ModelInfo {
  bool ok = false;
  int triangles = 0;
  Vector3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
  std::vector<Color> colours;  // each material's base colour, as sRGB
  std::string material;  // the first material's name
};

unsigned char toSrgb(float l) {
  float s = l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1 / 2.4f) - 0.055f;
  return (unsigned char)std::lround(std::fmin(std::fmax(s, 0.0f), 1.0f) * 255);
}

ModelInfo readModel(const std::string& name) {
  ModelInfo info;
  std::string path = std::string(TRAINER_ROOT) + "/assets/models/" + name + ".glb";
  cgltf_options options{};
  cgltf_data* data = nullptr;
  if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success) return info;
  if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success) {
    cgltf_free(data);
    return info;
  }
  for (cgltf_size m = 0; m < data->meshes_count; m++)
    for (cgltf_size p = 0; p < data->meshes[m].primitives_count; p++) {
      const cgltf_primitive& prim = data->meshes[m].primitives[p];
      for (cgltf_size a = 0; a < prim.attributes_count; a++) {
        if (prim.attributes[a].type != cgltf_attribute_type_position) continue;
        const cgltf_accessor* acc = prim.attributes[a].data;
        info.triangles += int((prim.indices ? prim.indices->count : acc->count) / 3);
        for (cgltf_size i = 0; i < acc->count; i++) {
          float v[3];
          cgltf_accessor_read_float(acc, i, v, 3);
          info.lo = Vector3Min(info.lo, {v[0], v[1], v[2]});
          info.hi = Vector3Max(info.hi, {v[0], v[1], v[2]});
        }
      }
    }
  for (cgltf_size m = 0; m < data->materials_count; m++) {
    if (m == 0 && data->materials[m].name) info.material = data->materials[m].name;
    const float* c = data->materials[m].pbr_metallic_roughness.base_color_factor;
    info.colours.push_back({toSrgb(c[0]), toSrgb(c[1]), toSrgb(c[2]), 255});
  }
  // The game reads positions as they are in the file, so a model must not
  // lean on a node's transform.
  for (cgltf_size n = 0; n < data->nodes_count; n++) {
    const cgltf_node& node = data->nodes[n];
    bool moved = node.has_matrix || (node.has_translation && Vector3Length({node.translation[0], node.translation[1],
                                                                            node.translation[2]}) > 1e-5f) ||
                 (node.has_scale && std::fabs(node.scale[0] * node.scale[1] * node.scale[2] - 1) > 1e-5f) ||
                 (node.has_rotation && std::fabs(node.rotation[3]) < 0.99999f);
    CHECK(!moved, "%s: node %s carries a transform", name.c_str(), node.name ? node.name : "?");
  }
  info.ok = info.triangles > 0;
  cgltf_free(data);
  return info;
}

bool has(const ModelInfo& m, Color c, int tolerance = 6) {
  for (auto& k : m.colours)
    if (std::abs(k.r - c.r) <= tolerance && std::abs(k.g - c.g) <= tolerance && std::abs(k.b - c.b) <= tolerance)
      return true;
  return false;
}

// The most triangles a model may have. One of a kind can be rich; what
// stands in thousands has to be lean, and leanest of all far from the road.
int budget(const std::string& n) {
  auto starts = [&](const char* p) { return n.rfind(p, 0) == 0; };
  auto any = [&](std::initializer_list<const char*> ps) {
    for (auto p : ps)
      if (starts(p)) return true;
    return false;
  };
  bool far = n.size() > 4 && n.compare(n.size() - 4, 4, "_far") == 0;
  // The Utah plants' far twins keep the near atlas and a share of its
  // cards (tools/plants/textured_far.py), so they look like the same plant.
  if (far && any({"juniper_", "pinyon_"})) return 200;
  if (far && any({"sage_", "yucca_", "rabbitbrush_"})) return 70;
  if (far && any({"tree_", "birch_", "autumn_", "spring_"})) return 120;  // (the broadleaves likewise: tools/plants/build_broadleaf.py)
  // The real-height oaks (tools/plants/build_oak.py): drawn instanced near the road (Scenery::treeLayer), the
  // full model within kTreeNear of the camera, the mid twin to kTreeLite, the far twin past that and away from it.
  // The woods' other trees made the same way (tools/plants/build_woodtrees.py) likewise.
  // And the same trees in autumn leaf (the atlases "oakau" ...: build_oak.py autumn, build_woodtrees.py autumn).
  // Rotorua's trees made the same way (tools/plants/build_rotorua_trees.py): coast redwood, radiata pine, kanuka.
  // The Alpine stage's likewise (tools/plants/build_alpine_trees.py): Norway spruce, European larch, arolla pine.
  // The Fjords stage's likewise (tools/plants/build_fjord_trees.py): downy birch, Scots pine, rowan.
  // The Lapland stage's likewise (tools/plants/build_lapland_trees.py): the spruce in snow, Scots pine in winter, mountain birch.
  // The Dunes stage's likewise (tools/plants/build_dunes_trees.py): the plantations' black pine, the open dunes' Scots pine.
  // The Cherry blossom valley's likewise (tools/plants/build_sakura_trees.py): the Somei-yoshino cherry in bloom, the sugi.
  // Tuscany's and Provence's likewise (tools/plants/build_med_trees.py): the Italian cypress and the stone pine as
  // the oaks; the olive, planted by the thousand in its groves' rows, in fewer.
  // The Savanna's likewise (tools/plants/build_savanna_trees.py): the umbrella thorn and the fever tree, as the oaks.
  // The Red rock canyon's likewise (tools/plants/build_canyon_trees.py): the Utah juniper and the two-needle pinyon, as the oaks.
  // The British stages' common hawthorn likewise (tools/plants/build_hawthorn_trees.py), as the oaks.
  // Lapland's snow-loaded spruces (tools/plants/build_tykky.py): a hundred clumps of snow each; the far level's 220 for
  // the needles under them.
  if (starts("tykkygeo_")) {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0;
    return far ? 220 : mid ? 900 : 3000;
  }
  if (starts("olivetree_")) {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0;
    return far ? 100 : mid ? 800 : 3000;
  }
  if (any({"oak_", "beech_", "hornbeam_", "maple_", "silverbirch_", "oakau_", "beechau_", "hornbeamau_", "mapleau_", "silverbirchau_",
           "sequoia_", "radiata_", "kunzea_", "spruce_", "larch_", "arolla_", "downybirch_", "nordpine_", "rowan_",
           "snowspruce_", "snowscots_", "mtnbirch_", "corsican_", "dunescots_", "yoshino_", "sugi_", "ccypress_", "umbrella_",
           "tortilis_", "yfever_", "osteo_", "edulis_", "thorn_"})) {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0;
    return far ? 150 : mid ? 1200 : 4500;
  }
  // The Rainforest's trees made the same way (tools/plants/build_rftrees.py), their buttresses grown out of the
  // bole; the two emergents (kapok, almendro) a little more.
  if (any({"gavilan_", "virola_", "ceiba_", "almendro_"})) {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0, big = any({"ceiba_", "almendro_"});
    return far ? (big ? 170 : 150) : mid ? (big ? 1400 : 1200) : (big ? 6500 : 5000);
  }
  // The shrubs (tools/plants/build_shrubs.py), instanced in levels near the way: a few hundred to a stage.
  if (any({"bramble_", "hollybush_", "greywillow_", "greenalder_", "mugo_", "mastic_", "camellia_", "manuka_", "miconia_"})) {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0;
    return far ? 50 : mid ? 350 : 1500;
  }
  // The shrine road's gates (tools/buildings/build_torii.py), a dozen in a row, ridden under: in levels like the lanterns.
  if (starts("torii")) return far ? 60 : n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0 ? 400 : 2000;
  // The trail's and the shrine's furniture (tools/buildings/build_trailprops.py): the sign and lanterns
  // instanced in levels (full within 14 m), the posts and the boardwalk's sections few and small.
  if (!far && any({"trailhead", "lantern"})) {
    if (n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0) return 400;
    return n == "trailhead" ? 2500 : 1500;
  }
  // The farm's and the shore's things (tools/buildings/build_farmprops.py): a handful to a stage.
  {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0;
    if (starts("moulin_sails")) return far ? 30 : mid ? 250 : 700;
    if (starts("moulin")) return far ? 60 : mid ? 600 : 2200;
    if (starts("borie")) return far ? 40 : mid ? 400 : 1500;
    if (far && any({"haybale_", "hives", "fishrack", "naust", "windpump", "boat_"})) return 50;
    if (any({"naust", "windpump"})) return 1500;
    if (starts("fishrack")) return 1200;
    if (starts("boat_")) return 900;
    if (starts("hives")) return 700;
    if (!far && any({"haybale_", "standing_stone_"})) return 500;
  }
  if (starts("town_wall_")) return far ? 40 : 260;  // a hundred and more lengths of it round a town
  // The named routes' landmarks (tools/buildings/build_churches.py, build_ruins.py): one or two to a stage, in levels.
  // And what stands by the road (tools/buildings/build_roadside.py), seen from a few metres; the crash barriers' panels
  // round every hairpin the leanest.
  {
    const bool mid = n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0;
    if (any({"church_", "chapel", "stavechurch", "abbey", "chateau", "town_gate", "town_tower", "refuge", "castle_ruin", "inn", "stone_circle", "lost_temple", "natural_arch"}))
      return far ? 120 : mid ? 2000 : 8000;
    if (starts("fox")) return far ? 100 : mid ? 900 : 3500;
    if (starts("cordyline_")) return far ? 185 : mid ? 480 : 1800;
    if (any({"barrier", "marker_"})) return far ? 40 : 260;
    if (any({"stall_", "camper", "fountain", "well", "lookout", "fishingboat_"})) return far ? 40 : mid ? 1200 : starts("camper") ? 4500 : 2500;
    if (any({"cairn", "cross", "vent", "cattleguard", "fencepost", "colsign", "delineator", "milemarker", "sign_fall"})) return far ? 40 : any({"cairn", "cross", "vent"}) ? 1500 : 900;
  }
  if (starts("azalea_")) return far ? 30 : n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0 ? 180 : 700;
  if (starts("boardwalk_")) return 900;
  if (starts("trailpost_")) return 400;
  if (far && any({"chalet", "adobe", "cabin", "cottage", "rondavel", "enginehouse", "croft", "fjordhouse_", "farmhouse", "mas_", "minka_", "villa", "dunehouse", "lighthouse", "beachhut_", "pagoda", "temple", "longhouse"})) return 60;  // (a house's outline and colours: tools/buildings)
  // The stone cottages (tools/buildings: "cottage" and its variants) are modelled in full, courses of slate, quoins,
  // gutters and all, and drawn instanced in levels (core/detail.h's kHouseNear, kHouseLite): the full model within
  // 45 m of the camera, the "_mid" twin (the same outline, the detail left to the atlas) to 160 m, the far twin past that.
  if (any({"chalet", "adobe", "cabin", "cottage", "rondavel", "croft", "fjordhouse_", "farmhouse", "mas_", "minka_", "villa", "dunehouse", "longhouse"}) && n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0) return 1500;
  if (any({"cottage", "croft", "fjordhouse_", "farmhouse", "mas_", "minka_", "villa", "dunehouse", "lighthouse", "pagoda", "temple", "longhouse"})) return 8000;  // (and the other rebuilt houses: tools/buildings/build_north, _med, _japan)
  // The textured animals (tools/animals): a herd's shapes and coats from across a field; a few dozen to a stage.
  if (far && starts("cow_")) return 160;
  if (far && any({"sheep_", "blackface_"})) return 100;
  if (far && any({"deer_", "sika_", "zebra_", "gazelle_"})) return 120;
  if (far && starts("reindeer_")) return 120;
  if (far && starts("marmot_")) return 40;
  if (far && any({"camel_", "giraffe_", "elephant_"})) return 140;
  // The woods' plants in real geometry (tools/plants/build_woodgeo.py): petals, bells, pinnae modelled, drawn
  // instanced near the trail (core/detail.h), each in three levels: full within ~8 m, _mid, _far.
  // The woods' floor likewise (tools/plants/build_woodfloor2.py): fallen leaves, twigs, stumps with their fungi, moss
  // cushions, bracken, wood sorrel and wood anemone, every leaf, cap and pinna a surface of its own.
  // The Alps' ground likewise (tools/plants/build_alpinegeo.py): alpenrose, bilberry, moss campion, mountain avens,
  // houseleek, dwarf juniper, fallen spruce cones and a dead limb, scree and lichened cobbles.
  // The Moor's plants likewise (tools/plants/build_moorgeo.py): ling and bell heather, western gorse, soft rush,
  // cotton grass, sphagnum, purple moor grass tussocks, tormentil.
  // The fjord's likewise (tools/plants/build_fjordgeo.py): crowberry, lingonberry, reindeer lichen, wood cranesbill,
  // globeflower, meadowsweet, lady fern, bladderwrack on a shore stone.
  // The meadow flowers of coast and fjord likewise (tools/plants/build_meadowgeo.py): thrift, sea campion, meadow
  // buttercup, white and red clover, bird's-foot trefoil.
  // The red rock canyon's floor likewise (tools/plants/build_canyongeo.py): prickly pear, claret cup, globemallow,
  // Mormon tea, blackbrush, Indian ricegrass, desert paintbrush, soil crust, sandstone slabs, a dead juniper limb.
  // The Mediterranean field edge and garrigue likewise (tools/plants/build_medgeo.py): corn poppy, rosemary, thyme,
  // grey-leaved cistus, Spanish broom, fennel, chicory, kermes oak, asphodel, limestone, ploughed clay.
  // The cherry valley's ground likewise (tools/plants/build_sakurageo.py): fallen cherry petals, sugi litter, dwarf
  // bamboo, butterbur, field horsetail, milk vetch, violet, painted fern, a mossy stone, dayflower.
  // The rainforest's floor likewise (tools/plants/build_rforestgeo.py): tropical leaf litter, hot lips, calathea,
  // dieffenbachia, anthurium, spikemoss, a young monstera, cyclanthus, piper, marasmius on rotting wood.
  // The savanna's ground likewise (tools/plants/build_savannageo.py): umbrella thorn litter, elephant and zebra dung,
  // aloe, sansevieria, Sodom apple, fireball lily, flame lily, barleria, indigofera, tribulus, commelina, aerva.
  // Lapland's snow likewise (tools/plants/build_wintergeo.py): spruce litter on snow, a reindeer's feeding crater,
  // dwarf birch, willow, sedge tops, juniper and Labrador tea out of the snow, snowed-over boulders and a stump, hoof tracks.
  // Rotorua's ground likewise (tools/plants/build_rotoruageo.py): redwood and radiata litter, kidney fern, hen and chickens
  // fern, prickly shield fern, umbrella moss, nodding clubmoss, silica sinter, a sulphur vent, pumice, sun orchids.
  // The Dunes' ground likewise (tools/plants/build_dunesgeo.py): black pine litter, grey dune moss, sand sedge, grey
  // hair-grass, burnet rose, creeping willow, viper's bugloss, dune pansy, hawkweed, polypody, blown sand, a rabbit burrow.
  const bool geo = any({"bluebellgeo_", "ramsonsgeo_", "cowparsleygeo_", "maleferngeo_", "leafgeo_", "twiggeo_", "stumpgeo_", "mossgeo_",
                        "brackengeo_", "sorrelgeo_", "anemonegeo_", "alpenrosegeo_", "bilberrygeo_", "campiongeo_", "dryasgeo_",
                        "houseleekgeo_", "junipergeo_", "conegeo_", "limbgeo_", "screegeo_", "cobblegeo_", "heathergeo_", "bellheathergeo_",
                        "gorsegeo_", "rushgeo_", "cottongrassgeo_", "sphagnumgeo_", "tussockgeo_", "tormentilgeo_", "crowberrygeo_", "lingonberrygeo_",
                        "cladoniageo_", "cranesbillgeo_", "globeflowergeo_", "meadowsweetgeo_", "ladyferngeo_", "wrackgeo_", "thriftgeo_", "seacampiongeo_",
                        "buttercupgeo_", "clovergeo_", "trefoilgeo_", "pricklypeargeo_", "claretcupgeo_", "globemallowgeo_", "mormonteageo_", "blackbrushgeo_",
                        "ricegrassgeo_", "paintbrushgeo_", "crustgeo_", "slabgeo_", "snaggeo_", "poppygeo_", "rosemarygeo_", "thymegeo_", "cistusgeo_",
                        "broomgeo_", "fennelgeo_", "chicorygeo_", "kermesgeo_", "asphodelgeo_", "limestonegeo_", "clodgeo_", "petalgeo_", "cedarlittergeo_",
                        "sasageo_", "fukigeo_", "horsetailgeo_", "gengegeo_", "violetgeo_", "paintedferngeo_", "mossstonegeo_", "dayflowergeo_",
                        "tropleafgeo_", "hotlipsgeo_", "calatheageo_", "dieffengeo_", "anthuriumgeo_", "selaginellageo_", "monsterageo_",
                        "cyclanthusgeo_", "pipergeo_", "marasmiusgeo_", "heliconiageo_", "earleafgeo_", "buriedgeo_", "thornlittergeo_", "dunggeo_", "aloegeo_", "sansevieriageo_",
                        "sodomgeo_", "scadoxusgeo_", "gloriosageo_", "barleriageo_", "indigoferageo_", "tribulusgeo_", "commelinageo_",
                        "aervageo_", "sprucesnowgeo_", "feedcratergeo_", "birchsnowgeo_", "willowsnowgeo_", "sedgesnowgeo_", "junipersnowgeo_",
                        "ledumsnowgeo_", "snowstonegeo_", "snowstumpgeo_", "hooftrackgeo_", "redwoodlittergeo_", "radiatalittergeo_", "kidneyferngeo_",
                        "henchickensgeo_", "pricklyshieldgeo_", "umbrellamossgeo_", "lycopodiellageo_", "sintergeo_", "sulphurgeo_", "pumicegeo_",
                        "orchidgeo_", "pinelittergeo_", "dunemossgeo_", "sandsedgegeo_", "greyhairgeo_", "burnetrosegeo_", "creepingwillowgeo_",
                        "buglossgeo_", "pansygeo_", "hawkweedgeo_", "polypodygeo_", "blowoutgeo_", "burrowgeo_"});
  if (geo && far) return 80;
  if (geo && n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0) return 500;
  if (geo) return 3000;
  if (n.find("bole_") != std::string::npos) return far ? 300 : n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0 ? 900 : 2600;  // (the trees' boles: tools/plants/build_boles.py)
  if (any({"fallen_", "oldstump_", "trailroots_"})) return far ? (any({"trailroots_"}) ? 240 : 60) : n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0 ? 700 : 2600;  // (scans, drawn instanced as the boulders: tools/plants/build_deadwood.py)
  if (far && starts("deadlog_")) return 60;  // (a fallen trunk in five sides, its limbs' stubs, its root plate on a card: tools/plants/build_woodfloor.py)
  if (far && any({"reeds_", "sedge_", "cattail_"})) return 12;  // (the water's edge: three crossed cards, tools/plants/build_waterside.py)
  // (6.4 m of a lavender row, six bushes: three upright cards crossed through each, a dome whichever way it is
  // seen, and two low ones along the row under them: tools/plants/build_provence.py.)
  if (far && starts("lavender")) return 40;
  // (The last plain plants, textured: tools/plants/build_last.py. Their twins are crossed cards, well inside this.)
  if (far && any({"rock_", "kopje_", "mossrock_"})) return 60;  // (a boulder's far level, drawn instanced: tools/rocks/build_boulders.py)
  if (far) return 30;
  // The textured plants (core/material.h): their detail is in their
  // textures and cut-outs, near the road only (a "_far" twin elsewhere).
  if (starts("cactus_")) return 500;
  if (starts("scrub_")) return 350;
  if (starts("drygrass_")) return 48;
  if (starts("pine_")) return 900;
  if (starts("flowers_") || starts("bush_")) return 240;
  if (starts("tuft_")) return 80;
  if (starts("cow_")) return 2400;
  if (any({"sheep_", "blackface_"})) return 1400;
  if (any({"deer_", "sika_", "zebra_", "gazelle_"})) return 1800;
  if (starts("reindeer_")) return 1800;  // (tools/animals/build_reindeer.py: the Winter's Lapland reindeer)
  if (starts("marmot_")) return 600;
  if (starts("bird_")) return 900;  // (tools/animals/build_birds.py: a frame of a bird's wingbeat, or a pose)
  if (any({"mam_collie_", "mam_trailcat_"})) return 8000;  // (tools/animals/build_companions.py: one, close to the camera)
  if (any({"mam_giraffe_", "mam_elephant_"})) return 2400;  // (tools/animals/build_herds.py)
  if (starts("mam_")) return 1800;  // (tools/animals/build_mammals.py: a frame of a mammal's stride, or a pose; its own check holds the small ones to 900)
  if (any({"camel_", "giraffe_", "elephant_"})) return 2400;
  if (any({"fern_", "bracken_"})) return 120;  // (bracken: the Autumn woods' fern, tools/plants/build_autumn.py)
  // The water's edge (tools/plants/build_waterside.py): in bands along every shore, so a few cards each.
  if (any({"reeds_", "cattail_"})) return 120;
  if (starts("sedge_")) return 80;
  // The Cornish cliff tops (tools/plants/build_coast.py): gorse, a dome of its dense surface with sprays of
  // shoots standing out of it; thrift in clumps along the cliff's edge, a small dome and four cards.
  if (starts("gorse_")) return 150;
  if (starts("thrift_")) return 40;
  // A Cornish hedge (tools/buildings/build_coast_buildings.py): 4 m of it, laid end to end for as long as it runs.
  if (starts("cornish_hedge")) return 260;
  // Cornwall's working boats (blender/coast.py): a few in a harbour, with their gear aboard.
  if (starts("fishingboat_")) return 900;
  if (any({"juniper_", "pinyon_"})) return 900;
  if (any({"sage_", "yucca_", "rabbitbrush_"})) return 300;
  // The broadleaves and birches: a trunk, limbs and cards of leaf sprays.
  if (any({"tree_", "birch_", "autumn_", "spring_"})) return 1200;
  // The Spring woods' floor and edges (tools/plants/build_spring.py): drifts of bluebells and clumps of ramsons in
  // thousands under the trees (crossed and laid-back cards), stands of cow parsley, hawthorns in blossom.
  // The Winter's Lapland (tools/plants/build_lapland.py, build_lapgear.py): narrow snowy spruces, Scots pines,
  // crown-snow-loaded spruces on the fell tops, mountain birches, a kelo snag, willow twigs and buried young spruces in
  // the snow; a laavu (lean-to) with its fire ring and woodshed, the winter bike route's poles and signs, a woodpile.
  if (starts("lapspruce_")) return 320;
  if (starts("tykky_")) return 440;
  if (starts("lappine_")) return 700;
  if (starts("fellbirch_")) return 1200;
  if (starts("kelo_")) return 420;
  if (starts("twigs_")) return 40;
  if (starts("buried_")) return 130;
  if (starts("laavu_")) return 3000;
  if (any({"trailpole_", "trailsign_"})) return 200;
  if (starts("woodpile_")) return 320;
  // The Volcano stage as Rotorua (tools/plants/build_rotorua.py): coast redwoods and radiata pines (baked into
  // impostors far off), silver ferns (each frond twice: green above, silver beneath), wheki and mamaku tree ferns,
  // kanuka, the geothermal ground's stunted kanuka, crown ferns, tangle fern, mud pools. (Their far twins: three
  // crossed cards, inside the 30 above.)
  if (starts("redwood_")) return 1400;
  if (starts("radpine_")) return 1000;
  if (any({"ponga_", "wheki_"})) return 450;
  if (starts("mamaku_")) return 500;
  if (starts("kanuka_")) return 900;
  if (starts("geokanuka_")) return 260;
  if (starts("crownfern_")) return 140;
  if (starts("tanglefern_")) return 160;
  if (starts("mudpot_")) return 300;
  // The Dunes stage as the Schoorlse Duinen (tools/plants/build_schoorl.py): black pines, Scots pines and dead
  // pines standing (baked into impostors far off), self-sown young pines, sea buckthorn, mats of creeping willow
  // and crowberry, a pine's roots laid bare at a blowout's edge. (Their far twins: three crossed cards, inside
  // the 30 above.)
  if (starts("blackpine_")) return 1400;
  if (starts("scotspine_")) return 900;
  if (starts("deadpine_")) return 420;
  if (starts("youngpine_")) return 160;
  if (starts("seabuckthorn_")) return 300;
  if (any({"creepwillow_", "crowberry_"})) return 140;
  if (starts("rootplate_")) return 450;
  if (starts("bluebell_")) return 80;
  if (any({"ramsons_", "cowparsley_"})) return 48;
  if (starts("mayblossom_")) return 160;
  // The woodland floor of both woods (tools/plants/build_woodfloor.py): drifts of fallen leaves lying flat in
  // thousands (two rings of eight vertices, cut out by the atlas), fallen branches, a fallen trunk here and there
  // (snapped, or windthrown with its root plate), male ferns, tufts of sulphur tuft.
  if (starts("litter_")) return 24;
  if (starts("branch_")) return 180;
  if (starts("deadlog_")) return 480;
  if (starts("malefern_")) return 200;
  if (starts("fungi_")) return 100;
  // Tuscany's and Provence's olives and stone pines likewise (tools/plants/build_more.py), in fewer triangles.
  // (The cypresses and the cherries, textured too, keep the plain trees' budget below; so do the
  // Cherry blossom valley's cedars, bamboos and azaleas: tools/plants/build_japan.py; and the palms,
  // tree ferns and jungle ferns: tools/plants/build_tropic.py; and the Savanna's thorns, baobab and grass and the
  // Rainforest's trees and kapoks: tools/plants/build_wild.py.)
  if (any({"olive_", "stonepine_"})) return 500;
  // The Rainforest's understorey (tools/plants/build_rainforest.py): heliconias, big leaves and seedlings along the
  // trail in thousands, slender palms; lianas (ropes, so more triangles than cards would be), one buttressed giant
  // to a stretch of forest, mossy fallen trunks.
  if (any({"heliconia_", "bigleaf_"})) return 240;
  if (starts("seedlings_")) return 60;
  if (starts("rfpalm_")) return 280;
  if (starts("liana_")) return 620;
  if (starts("rfgiant_")) return 1000;
  if (starts("rflog_")) return 260;
  // The Savanna's bushed grassland (tools/plants/build_savanna.py): thorn bushes and whistling thorns in stands,
  // one candelabra euphorbia or fever tree here and there, red oat tussocks in many thousands (a few bent cards),
  // clumps of Sansevieria, termite mounds (lumpy earth, so geometry: with the old plain "termite", further down).
  if (starts("thornbush_")) return 190;
  if (starts("whistling_")) return 230;
  if (starts("euphorbia_")) return 400;
  if (starts("fevertree_")) return 520;
  if (any({"redoat_", "sansevieria_"})) return 30;
  // US roadside furniture (tools/plants/build_utah.py).
  if (any({"delineator", "milemarker", "sign_fall"})) return 260;
  if (any({"cattleguard", "fencepost", "telepole"})) return 1000;
  // Sculpted sandstone (tools/rocks): bedding and undercuts in the geometry.
  if (starts("redrock_")) return 700;
  if (starts("hoodoo_")) return 1500;
  // The boulders from photo scans (tools/rocks/build_boulders.py), drawn
  // instanced near the road (detail.h): full close up, "_mid" out to 40 m.
  if (any({"rock_", "kopje_", "mossrock_"}) && n.size() > 4 && n.compare(n.size() - 4, 4, "_mid") == 0) return 600;
  if (any({"rock_", "kopje_", "mossrock_"})) return 2600;
  // The Rainforest's canopy trees and kapoks (tools/plants/build_wild.py): the plain trees' budget below and
  // their buttresses, solid (a plate with two sides and a rounded top edge: 21 triangles each of a canopy tree's
  // three, 27 of a kapok's five).
  if (starts("jungle_") && !far) return 250;
  if (starts("kapok_") && !far) return 330;
  // Trees: a forest of them near the road.
  if (any({"pine_", "cactus_", "snowpine_", "palm_", "cypress_", "olive_", "hawthorn_", "datepalm_", "treefern_", "jungle_", "kapok_", "acacia_", "stonepine_", "sakura_", "cedar_", "bamboo_"}))
    return 240;
  // Rocks and ground cover, scattered in thousands.
  if (any({"rock_", "bush_", "flowers_", "redrock_", "scrub_", "heather_", "marram", "haybale_", "sledge", "toadstool", "sandrock_", "dunegrass_", "lavarock_", "hibiscus_", "mossrock_", "junglefern_", "kopje_", "savgrass_", "lupin_", "poppy_", "azalea_"}))
    return 190;
  // The undergrowth along a trail: thousands, right under the camera.
  if (any({"fern_", "tuft_", "drygrass_"})) return 40;
  // The stump, the fallen log and the trail's roots and log pile (tools/plants/build_woodfloor.py): bark from the
  // trees' scans, sawn end grain, roots that swell out of the stump and go under the soil. The stump's far twin
  // (a quarter of it) is what stands along the trail beyond the first few metres.
  if (starts("stump")) return 400;
  if (starts("log")) return 500;
  if (starts("obst_roots") || starts("obst_logs")) return 1500;
  if (starts("barrier") || starts("bermboard") || starts("trailpost_") || starts("trail_warn")) return 130;
  if (starts("obst_")) return 700;  // a trail's obstacles: a dozen to a stage
  if (any({"marker_", "wall", "boardwalk", "hoodoo_", "standing_stone_", "log", "sheep", "boat_", "parasol_", "macaw", "mist", "termite", "fishrack", "lavender", "borie", "hives", "torii", "lantern", "streetlamp", "vending", "billboard"})) return 260;
  if (any({"cow", "marmot", "cloud_", "gantry_", "deer", "vines", "snowman", "beachhut_", "trailhead", "camel", "well", "tent", "vent", "stonehead", "plume", "outrigger", "zebra", "giraffe", "elephant", "gazelle", "baobab"})) return 600;
  // The rider and bike, textured (tools/rider): one on screen, seen close.
  if (n == "mtb_body") return 64000;  // the hero rider's trunk: his jersey's folds and the pack on his back are modelled
  if (n == "mtb_head") return 30000;  // and his head, a part of its own to turn: his face, helmet, glasses and straps
  if (n == "rider_body") return 24000;  // the road rider's jersey, its loaded pockets modelled
  if (n == "rider_head") return 32000;  // the same head, in a helmet whose vents are holes
  if (any({"bike_", "rider_", "mtb_"})) return 20000;
  return 2500;  // houses, the camper, the summit arch: a handful to a stage
}

// Parts the game assembles (they hang from a pivot, not the ground), and
// the few models that are meant to go below their origin: boats float,
// the boardwalk's posts go down into the wet, the trail's signs and a
// shrine's gates and lanterns are set 0.3 m into the ground, standing stones are set
// into the hillside, and so are a named route's stone circle, rock arch
// and temple steps, which stand on rough ground.
bool offTheGround(const std::string& n) {
  // (A flying bird's origin is its middle, between its wings; a standing one's is on the ground.)
  if (n.rfind("bird_", 0) == 0 && n.find("_stand") == std::string::npos) return true;
  // (A running mammal's frames keep the ground at the origin: in the air between strides its feet are off it.)
  if (n.rfind("mam_", 0) == 0 && (n.find("_r") != std::string::npos || n.find("_t") != std::string::npos || n.find("_w") != std::string::npos) && std::isdigit(static_cast<unsigned char>(n.back()))) return true;
  for (const char* p : {"cloud_", "bike_", "rider_", "mtb_", "boat_", "fishingboat_", "boardwalk", "trailpost_", "moulin", "borie", "hives", "fishrack", "naust", "windpump", "trailhead", "torii", "lantern", "standing_stone_", "stone_circle", "natural_arch", "lost_temple",
                        "castle_ruin", "inn", "fox", "church_", "chapel", "stavechurch", "abbey", "chateau", "town_gate", "town_wall_", "town_tower", "refuge", "barrier", "marker_", "stall_", "cordyline_", "camper", "fountain",
                        "well", "lookout", "cairn", "cross", "vent", "cattleguard", "fencepost", "colsign", "delineator", "milemarker", "sign_fall"})
    if (n.rfind(p, 0) == 0) return true;
  return false;
}

void testSceneryModels() {
  std::map<std::string, ModelInfo> models;
  // The game loads every .glb in the folder.
  std::vector<std::string> names;
  for (auto& e : std::filesystem::directory_iterator(std::string(TRAINER_ROOT) + "/assets/models"))
    if (e.path().extension() == ".glb") names.push_back(e.path().stem().string());
  CHECK(names.size() > 50, "only %zu models found", names.size());
  for (auto& n : names) {
    ModelInfo m = readModel(n);
    CHECK(m.ok, "%s.glb is missing or empty", n.c_str());
    if (!m.ok) continue;
    models[n] = m;
    CHECK(m.triangles <= budget(n), "%s has %d triangles, over its budget of %d", n.c_str(), m.triangles, budget(n));
    // Everything else stands on the ground at its origin.
    // (A boulder from a scan is cut where it was buried: its sides run 12 cm on into the soil.)
    // (A scanned trunk has a limb that props into the soil; a stump comes with the litter round it, whose edge goes under.)
    // (A tree's bole runs on down 1.25 m, for the bank it may stand on: any less and its roots hang in the air.)
    const float sunk = n.find("bole_") != std::string::npos ? 1.3f : n.rfind("fallen_", 0) == 0 || n.rfind("oldstump_", 0) == 0 || n.rfind("trailroots_", 0) == 0 ? 0.34f : n.rfind("rock_", 0) == 0 || n.rfind("kopje_", 0) == 0 || n.rfind("mossrock_", 0) == 0 ? 0.16f : 0.12f;
    // (The stone cottages stand on slopes: their walls run on 0.8 m below the ground line, as a footing.)
    if (n.rfind("cottage", 0) == 0 || n.rfind("croft", 0) == 0 || n.rfind("fjordhouse_", 0) == 0 || n.rfind("farmhouse", 0) == 0 || n.rfind("mas_", 0) == 0 || n.rfind("minka_", 0) == 0 || n.rfind("villa", 0) == 0 || n.rfind("dunehouse", 0) == 0 ||
        n.rfind("lighthouse", 0) == 0 || n.rfind("beachhut_", 0) == 0 || n.rfind("pagoda", 0) == 0 || n.rfind("temple", 0) == 0 || n.rfind("longhouse", 0) == 0) CHECK(m.lo.y > -0.9f && m.lo.y < -0.7f, "%s: its footing ends at %.2f m, not 0.8 m down", n.c_str(), m.lo.y);
    else if (n.find("bole_") != std::string::npos) CHECK(m.lo.y > -sunk && m.lo.y < -1.2f, "%s: its foot is at %.2f m, not 1.25 m down", n.c_str(), m.lo.y);
    else if (!offTheGround(n)) CHECK(m.lo.y > -sunk && m.lo.y < 0.12f, "%s: lowest point is at %.2f m, not on the ground", n.c_str(), m.lo.y);
  }
  // A far model is the near one in a few triangles: much lighter, about the same size.
  for (auto& [n, far] : models) {
    if (n.size() < 4 || n.compare(n.size() - 4, 4, "_far") != 0) continue;
    auto it = models.find(n.substr(0, n.size() - 4));
    CHECK(it != models.end(), "%s has no full model", n.c_str());
    if (it == models.end()) continue;
    const ModelInfo& near = it->second;
    // (A textured shrub is a few cards already: its twin is solid, with no
    // cut-outs to draw far off, and needn't be so much lighter.)
    const bool cards = n.rfind("scrub_", 0) == 0;
    CHECK(far.triangles * (cards ? 2 : 3) <= near.triangles, "%s (%d triangles) is not much lighter than the full model (%d)",
          n.c_str(), far.triangles, near.triangles);
    float hNear = near.hi.y - near.lo.y, hFar = far.hi.y - far.lo.y;
    if (n.rfind("fallen_", 0) == 0) hNear = near.hi.y, hFar = far.hi.y;  // (a scanned trunk's limb down into the soil may go)
    CHECK(std::fabs(hFar - hNear) < 0.25f * hNear + 0.1f, "%s is %.2f m tall, the full model %.2f m", n.c_str(), hFar, hNear);
    if (n == "trailhead_far") continue;  // (without its bike rack, thin tube nobody sees at 50 m)
    float wNear = near.hi.x - near.lo.x, wFar = far.hi.x - far.lo.x;
    CHECK(std::fabs(wFar - wNear) < 0.4f * wNear + 0.1f, "%s is %.2f m wide, the full model %.2f m", n.c_str(), wFar, wNear);
  }
}

// Lavender is a row of round bushes: grey-green leaves under violet
// flowers. The models are textured (tools/plants/build_provence.py, whose
// own check sees that the flowers painted in the atlas are violet): here,
// that they are the atlas's models and the size of a row.
void testLavender() {
  for (const char* name : {"lavender", "lavender_far", "lavender_end"}) {
    ModelInfo m = readModel(name);
    CHECK(m.ok, "%s is missing", name);
    if (!m.ok) continue;
    CHECK(m.material == "plant:provence", "%s: its material is %s, not the Provence atlas", name, m.material.c_str());
    // 6.4 m of row, end to end with the next, bushes about a metre across
    // and knee to waist high, so the ground shows between rows 1.75 m
    // apart. (A model's width is its cards', whose edges are cut away: the
    // bushes themselves are a hand narrower each side.)
    const bool end = std::string(name) == "lavender_end";
    CHECK(std::fabs(m.lo.x + 3.2f) < 0.01f, "%s begins at %.2f m", name, m.lo.x);
    // A row's last segment stops short, in a last bush down to the ground.
    if (end) CHECK(m.hi.x > 2.3f && m.hi.x < 2.9f, "%s ends at %.2f m", name, m.hi.x);
    else CHECK(std::fabs(m.hi.x - 3.2f) < 0.01f, "%s ends at %.2f m", name, m.hi.x);
    CHECK(m.hi.z - m.lo.z > 0.8f && m.hi.z - m.lo.z < 1.5f, "%s is %.2f m across", name, m.hi.z - m.lo.z);
    CHECK(m.hi.y > 0.5f && m.hi.y < 1.0f, "%s is %.2f m tall", name, m.hi.y);
    // Thousands of them, rows 1.75 m apart out to 80 m from the road.
    CHECK(m.triangles * 3 <= (std::string(name) == "lavender_far" ? 120 : 900), "%s is %d vertices as drawn", name, m.triangles * 3);
  }
  // The vines likewise: a hedge of leaves on a trellis, a segment of a row.
  ModelInfo v = readModel("vines");
  CHECK(v.ok && v.material == "plant:provence", "the vines' material is %s, not the Provence atlas", v.material.c_str());
  CHECK(std::fabs(v.lo.x + 3.2f) < 0.01f && std::fabs(v.hi.x - 3.2f) < 0.01f, "the vines run from %.2f to %.2f m", v.lo.x, v.hi.x);
  CHECK(v.hi.y > 1.5f && v.hi.y < 1.9f && v.hi.z - v.lo.z < 0.9f, "the vines are %.2f m tall, %.2f m across", v.hi.y, v.hi.z - v.lo.z);
}

// The numbers src/rider.cpp builds a rider from (game axes: X forward, Y up).
struct BikeSpec {
  const char* frame, *front, *armR, *armL, *wheel, *pedal, *body, *head, *thigh, *shin, *foot;
  float neckX, neckY;  // the head's pivot (rider.cpp Geometry::neck)
  float wheelRadius, rearX, frontX, pedalTop, barsReach, bodyTop;
  std::vector<const char*> moving;  // the suspension's parts, which move about on the frame
};

void testRiderParts(const BikeSpec& b) {
  ModelInfo wheel = readModel(b.wheel), frame = readModel(b.frame), crank = readModel("bike_crank"),
            pedal = readModel(b.pedal), body = readModel(b.body), thigh = readModel(b.thigh), shin = readModel(b.shin),
            foot = readModel(b.foot), front = readModel(b.front), armR = readModel(b.armR), armL = readModel(b.armL), head = readModel(b.head);
  for (auto* m : {&wheel, &frame, &crank, &pedal, &body, &thigh, &shin, &foot, &front, &armR, &armL, &head})
    CHECK(m->ok, "a part of %s is missing", b.frame);
  if (failures) return;
  // The suspension's parts hold the axles with the frame.
  int movingTris = 0;
  for (const char* n : b.moving) {
    ModelInfo m = readModel(n);
    CHECK(m.ok, "%s is missing", n);
    if (!m.ok) return;
    CHECK(m.lo.y > 0.1f, "%s reaches down to %.2f m, into the road", n, m.lo.y);
    frame.lo = Vector3Min(frame.lo, m.lo);
    frame.hi = Vector3Max(frame.hi, m.hi);
    movingTris += m.triangles;
  }
  // The wheel turns about its origin and its axle sits one radius up, so the tyre must reach that far, no more.
  float r = b.wheelRadius;
  CHECK(std::fabs(wheel.hi.x - r) < 0.006f && std::fabs(wheel.lo.x + r) < 0.006f, "%s radius is %.3f m, not %.2f", b.wheel,
        wheel.hi.x, r);
  CHECK(std::fabs(wheel.hi.y - r) < 0.006f && std::fabs(wheel.lo.y + r) < 0.006f, "%s is not round about its axle", b.wheel);
  // Crank arms 0.17 m long, one down and one up, pedal axles just beyond.
  CHECK(crank.lo.y < -0.17f && crank.lo.y > -0.21f && crank.hi.y > 0.17f && crank.hi.y < 0.21f,
        "crank arms reach %.3f and %.3f m, not 0.17", crank.lo.y, crank.hi.y);
  // The frame stands on its wheels' ground line and, with the front end
  // (fork, stem and bars, which turn), holds both axles.
  CHECK(frame.lo.x < b.rearX && std::max(front.hi.x, frame.hi.x) > b.frontX && front.lo.x > frame.lo.x, "%s does not span the axles", b.frame);
  CHECK(front.lo.y > 0.1f, "%s reaches down to %.2f m, into the road", b.front, front.lo.y);
  // The arms mirror each other, the right one on the right.
  CHECK(armR.lo.z > 0 && armL.hi.z < 0 && std::fabs(armR.hi.z + armL.lo.z) < 0.01f, "%s and %s are not a pair", b.armR, b.armL);
  CHECK(frame.lo.y > 0.1f, "%s reaches down to %.2f m, into the road", b.frame, frame.lo.y);
  // Thigh 0.44 m hip to knee, shin 0.45 m knee to ankle; both hang from their origin.
  CHECK(thigh.hi.y < 0.12f && thigh.lo.y < -0.44f && thigh.lo.y > -0.53f, "%s spans %.2f to %.2f m", b.thigh, thigh.lo.y, thigh.hi.y);
  CHECK(shin.hi.y < 0.08f && shin.lo.y < -0.44f && shin.lo.y > -0.48f, "%s spans %.2f to %.2f m", b.shin, shin.lo.y, shin.hi.y);
  // The foot is drawn level at the ankle with the pedal's axle 0.075 m below: the sole must come down to the
  // pedal's top and not through it.
  CHECK(pedal.hi.y < b.pedalTop, "%s top is %.3f m above its axle", b.pedal, pedal.hi.y);
  CHECK(foot.lo.y >= -0.075f + pedal.hi.y - 0.002f && foot.lo.y < -0.055f, "%s: sole is %.3f m below the ankle, pedal top %.3f",
        b.foot, -foot.lo.y, 0.075f - pedal.hi.y);
  // The frame's foremost point (the bars, the fork ends) must not be far ahead of the front axle.
  CHECK(std::max(frame.hi.x, front.hi.x) < b.barsReach, "%s reaches %.2f m forward", b.front, front.hi.x);
  // The body sits above the saddle.
  CHECK(body.lo.y > 0.8f && body.hi.y > 1.4f && body.hi.y < 1.6f, "%s spans %.2f to %.2f m", b.body, body.lo.y, body.hi.y);
  // The head hangs from its pivot at the collar (it turns about it), up to the helmet's crown, and its neck runs
  // on down below the pivot into the collar, so no gap opens when it turns.
  CHECK(head.hi.y + b.neckY > 1.55f && head.hi.y + b.neckY < b.bodyTop, "%s reaches %.2f m", b.head, head.hi.y + b.neckY);
  CHECK(head.lo.y < -0.02f && head.lo.y > -0.12f && head.lo.y + b.neckY < body.hi.y, "%s's neck stops %.3f m below its pivot", b.head, -head.lo.y);
  CHECK(std::fabs(head.lo.z + head.hi.z) < 0.02f, "%s is not about the middle", b.head);
  // The kit colours the game swaps for a profile's own, at full strength and shaded.
  for (float f : {1.0f, 0.86f}) {
    CHECK(has(body, shade(kJerseys[0].colour, f)), "%s has no jersey colour at %.2f", b.body, f);
    CHECK(has(body, shade(kJerseys[0].trim, f)), "%s has no trim colour at %.2f", b.body, f);
  }
  int total = frame.triangles + front.triangles + armR.triangles + armL.triangles + 2 * wheel.triangles + crank.triangles + 2 * pedal.triangles + body.triangles +
              2 * thigh.triangles + 2 * shin.triangles + 2 * foot.triangles + movingTris + head.triangles;
  // The mountain biker wears his kit's folds as geometry (tools/rider/hero.py): he is the one thing on screen the
  // whole ride, drawn once. The road rider's kit lies closer (tools/rider/roadie.py), so he takes less.
  const int limit = std::string(b.body) == "mtb_body" ? 160000 : 125000;
  CHECK(total < limit, "%s and rider are %d triangles", b.frame, total);
  std::printf("%s and rider: %d triangles\n", b.frame, total);
}

void testBoxInView() {
  // A camera at the origin looking down -Z, as raylib sets one up.
  Matrix view = MatrixLookAt({0, 0, 0}, {0, 0, -1}, {0, 1, 0});
  Matrix proj = MatrixPerspective(40 * DEG2RAD, 16.0 / 9.0, 1.0, 1000.0);
  Matrix vp = MatrixMultiply(view, proj);
  auto box = [](Vector3 c, float r) { return BoundingBox{{c.x - r, c.y - r, c.z - r}, {c.x + r, c.y + r, c.z + r}}; };
  CHECK(boxInView(box({0, 0, -50}, 5), vp), "a box straight ahead is in view");
  CHECK(!boxInView(box({0, 0, 50}, 5), vp), "a box behind the camera is not");
  CHECK(!boxInView(box({200, 0, -50}, 5), vp), "a box far off to the side is not");
  CHECK(!boxInView(box({0, 0, -2000}, 5), vp), "a box beyond the far plane is not");
  CHECK(boxInView(box({0, 0, 0}, 5), vp), "a box round the camera is in view");
  CHECK(boxInView(box({0, 0, -50}, 500), vp), "a box bigger than the view is in view");
  // Just out of sight to the right at 50 m (the view is about 32 m wide there), and the pad brings it in.
  CHECK(!boxInView(box({45, 0, -50}, 5), vp), "a box just off the side is not in view");
  CHECK(boxInView(box({45, 0, -50}, 5), vp, 12), "padding a box brings it into view");
  // The sun's flat view for shadows.
  Matrix ortho = MatrixMultiply(MatrixLookAt({0, 100, 0}, {0, 0, 0}, {0, 0, -1}), MatrixOrtho(-90, 90, -90, 90, 1, 300));
  CHECK(boxInView(box({80, 0, 0}, 5), ortho), "a box inside the shadow box is in");
  CHECK(!boxInView(box({120, 0, 0}, 5), ortho), "a box outside the shadow box is out");
}
}  // namespace

int main() {
  testSceneryModels();
  testLavender();
  testRiderParts({"bike_frame", "bike_front", "rider_arm_r", "rider_arm_l", "bike_wheel", "bike_pedal", "rider_body", "rider_head", "rider_thigh", "rider_shin", "rider_foot", 0.250f, 1.425f, 0.34f, -0.5f,
                  0.5f, 0.0125f, 0.62f, 1.85f});
  testRiderParts({"mtb_frame", "mtb_front", "mtb_arm_r", "mtb_arm_l", "mtb_wheel", "mtb_pedal", "mtb_body", "mtb_head", "mtb_thigh", "mtb_shin", "mtb_foot", 0.098f, 1.517f, 0.372f, -0.62f, 0.625f,
                  0.0165f, 0.72f, 1.85f, {"mtb_lowers", "mtb_swing", "mtb_stays", "mtb_rocker", "mtb_shock", "mtb_damper"}});
  testBoxInView();
  if (failures) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("models: all checks passed\n");
  return 0;
}

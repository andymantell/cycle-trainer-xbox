// The land round the road: a height grid built from the road's own
// heights, cut and filled where the road passes, with hills, lakes in the
// hollows and peaks beside a summit, coloured per triangle (or, with
// smooth shading, per vertex, with a normal per vertex: see `smooth`). Round the
// block, rings of ever coarser land carry it on out to the horizon, where
// the biome's distant mountains (or the sea) fade into the haze.
//
// Building is CPU only and safe on a worker thread; upload() must run on
// the thread that owns the GL context.
#pragma once
#include <vector>

#include "course.h"
#include "landform.h"
#include "meshes.h"
#include "mud.h"
#include "road.h"
#include "shapes.h"
#include "trail_earth.h"

// Singletrack lies on the land: the ground by it is level with the trail's
// edges, this far below its centre line (the rider's height), and leans with
// the hillside across it by up to kTrailMaxFall (rise per metre).
constexpr float kTrailSink = 0.045f;
constexpr float kTrailMaxFall = 0.14f;

// The land's grid spacing for a stage: 3 m, wider for a big one.
float terrainCell(const Road& road, float length);

// A coastline (Biome::cliffs): the sea along one side of the whole stage,
// the trail on the cliff tops above it. Laid along the trail's broad line
// (its axis: the trail smoothed over a few hundred metres, so its weaving
// and switchbacks don't show), with the sea on the outside of the stage's
// arc. At each point of the axis, `edge` is how far out (seaward) the cliff
// edge is, `top` the cliff's height above the water there and `beach` how
// much sand lies at its foot (a cove). Between the trail and the edge the
// land falls as a steep grass and bracken slope (the "hogsback") to a
// bench at the cliff top, then the cliff drops to the sea: where the trail
// is high, the cliff is well out below it; where low, the trail runs just
// above a beach.
struct Coastline {
  bool on = false;
  float step = 4;
  std::vector<Vector3> axis, out;  // the axis every `step` metres, and its seaward unit normal
  std::vector<float> edge, top, beach, trail;  // trail: the trail's furthest reach seaward of the axis
  std::vector<float> fall;  // how steeply the land falls from the trail to the cliff top (rise over run)
  std::vector<float> harbour;  // 0..1: a cove village's harbour here (its lane and quay: scenery)
  std::vector<Vector3> stacks;  // sea stacks: x, z and (y) the height of the top
  std::vector<float> stackR;    // and their radii
  // Where (x, z) is: `at` the axis index (fractional; past either end, the
  // nearest end), `q` how far seaward of the axis, `along` how far beyond
  // an end (negative before the start, 0 within).
  void locate(float x, float z, float* at, float* q, float* along = nullptr) const;
  float value(const std::vector<float>& v, float at) const;
  // How far past the cliff edge (x, z) is: negative on the land side.
  float past(float x, float z) const;
};

class Terrain {
 public:
  // smooth: soft rolling land instead of flat facets. The same triangles,
  // but each vertex gets the land's averaged normal and its own colour,
  // so light and colour blend across a triangle rather than stepping at
  // its edges. Costs a normal per vertex (12 bytes) on the GPU and a
  // little build time; drawing is no dearer.
  // plan: the land's plan for this road (landform.h), if already made
  // (buildStage makes it first to straighten the road over its bridges);
  // otherwise planned here.
  Terrain(const Course& c, const Road& road, bool smooth = false, const Landform* plan = nullptr);
  void upload();
  // A waterfall's falling water (Scenery::Fall::strands, each four points
  // across per row, top down), in the water's pass too: its flow, fast down the
  // middle and slower at the edges, is what water_ps draws as white water.
  // And spray, where each curtain off a ledge lands (lips) and at the foot:
  // crossed upright fans that water_ps draws as drifting mist.
  void addFall(const std::vector<std::vector<Vector3>>& strands, const std::vector<Vector3>& lips, Vector3 foot, Color water);
  // A stream's channel, cut into the land: a bed under the water, banks
  // rising from it to the ground either side, and the water in it (drawn
  // in the water's pass). The land's grid is too coarse for a channel a
  // metre or two wide, so the grid is sunk out of sight under it and the
  // channel laid over that as a finer mesh of its own (the "skin"), which
  // meets the land again a few metres out. Before upload().
  struct ChannelSpec {
    std::vector<Vector3> line;  // its middle, upstream first, about a metre apart (y unused)
    // Per point: the water's half width; how far the water's surface lies
    // under the lowest ground across it (the banks' height: 0 or less
    // runs it out over the ground, as at a ford); the water's depth; the
    // banks' width; and a level group (points sharing one > 0 lie at the
    // same level: a pool). flow: m/s for the water shader (0: from the fall).
    std::vector<float> half, cut, depth, bank, flow;
    std::vector<int> group;
    // A river's (landform.h River): its level at each point is given, not
    // found from the ground, and how much of a rapid it is.
    bool river = false;
    std::vector<float> level, rapid;
    Color water{};
    bool lake = true;  // stop where it runs down into a lake or the sea
    bool ford = false;  // it crosses a trail: the land under the trail is cut too (the trail dips through it)
  };
  void addChannel(const ChannelSpec& c);
  // 0..1: how far into a stream's channel (1 in its water, 0 past its
  // banks); with the water's level there (else -FLT_MAX).
  float channelAt(float x, float z, float* waterY = nullptr) const;
  // Beside a stream (within its banks and a metre and a half past them):
  // how far (x, z) is from the water's edge, in metres (less than 0 in
  // the water), the width of the bank on that side, and the water's level.
  // False where there's no stream. (For planting along the water: the
  // height over it is surfaceAt minus waterY.)
  bool waterEdge(float x, float z, float* fromEdge, float* bankWidth = nullptr, float* waterY = nullptr) const;
  // Whether (x, z) is on a channel's skin (where surfaceAt is the skin's
  // own height, which its triangles follow to within a few centimetres).
  bool onChannel(float x, float z) const {
    float outer = 1;
    carved(x, z, 0, nullptr, nullptr, &outer);
    return outer < 1;
  }
  // The channels as cut: each point's middle (y: the water's surface) and half width.
  struct Channel {
    std::vector<Vector3> pts;
    std::vector<float> half, bank;
    std::vector<int> group;
    bool river = false;        // a river's (landform.h River, the new ones)
    std::vector<float> rapid;  // of a river, by point: how much of a rapid it is, 0..1
  };
  const std::vector<Channel>& channels() const { return chans_; }
  // The ground a waterfall comes down: bare rock, dark and running wet, in
  // a band a few metres wide from its top to its foot (before upload()).
  // A column of steam (Scenery::Steam) in the water's pass, as spray is:
  // three upright fans crossed at 60 degrees, widening and thinning as it
  // rises and drifting `lean` downwind by the top. water_ps billows it
  // upwards at the scale of its width (the flow's second number).
  void addSteam(Vector3 base, float r, float h, Vector3 lean);
  void addFallRock(Vector3 top, Vector3 foot, Color rock);
  void queueUpload(UploadQueue& q);  // the same, a tile at a time
  void unload();
  std::vector<Tile> layout() const { return soup_.layout(); }  // the tiles, without the GPU
  size_t vertexCount() const;
  size_t skirtVertexCount() const;
  size_t waterVertexCount() const { return waterSoup_.pos.size(); }  // the lakes' sheet and the streams
  size_t waterSheetVertexCount() const { return waterSheet_; }      // the sheet alone (water_sheet.h)
  const TiledSoup& skirtSoup() const { return skirt_; }  // CPU side, for tests
  const TiledSoup& blockSoup() const { return soup_; }
  const Soup& waterSoup() const { return waterSoup_; }  // (before upload: for tests)

  float heightAt(float x, float z) const;    // bilinear on the grid
  // The drawn land's own height here, on its triangles (whose corners are
  // nudged sideways off the grid): what anything set down on the land
  // stands on. heightAt is the grid's smooth guess at it, within a few
  // centimetres on the level but a metre or more out on a steep slope.
  // (With a trail's earthworks on it: berms, jumps.)
  float surfaceAt(float x, float z) const;
  // The same without the earthworks: what they are heaped on.
  float landAt(float x, float z) const;
  // The trail's earthworks (trail_earth.h), set once by buildStage before
  // the scenery. road: the stage's, which must outlive this.
  void setEarth(TrailEarth e, const Road& road);
  const TrailEarth& earth() const { return earth_; }
  float earthAt(float x, float z) const;  // their height over the land here (0 away from them)
  float roadDistAt(float x, float z) const;  // metres from the road's centre line
  float roadSAt(float x, float z) const;     // course distance of the nearest bit of road
  float gullyAt(float x, float z) const;     // 0..1: how far down a stream's gully this is
  float riverLandAt(float x, float z) const;  // the same out over all the land that lies back to it (nothing's built or walled there)
  float riverAt(float x, float z) const;     // 0..1: how near a river's water (1 in it, 0 past its banks)
  // On a coast (Coastline): -1 inland of the trail, 0..1 on the way out
  // from it to the cliff edge, 2 + how sandy (0..1) past the edge. 
  // Elsewhere -1.
  float coastAt(float x, float z) const;
  // The land's own colour and photo material (material.h) here, as its
  // triangle there was painted: what a trail's edges fade into.
  Color groundAt(float x, float z, uint8_t* material = nullptr) const;
  // The land exactly as it is drawn at (x, z): on its triangle there, its
  // corners' colours, materials, normals and wet-band numbers blended as
  // the GPU blends them. What a trail's (or a roller's) edges must carry
  // where they sink into the land, so the join can't be seen (groundAt is
  // one cell's flat colour, a few percent off the drawn land and changing
  // in steps: the trail's sides showed as a band of bricks, 2026-12-16).
  struct LandLook {
    Color col{128, 128, 128, 255};
    uint8_t m0 = 0, m1 = 0;  // the two strongest materials
    float w1 = 0;            // m1's share (0..1)
    Vector3 n{0, 1, 0};
    float u = 0;             // the land's texture u (2 + height over the water; world_ps)
  };
  LandLook landLookAt(float x, float z) const;
  // A trail's cross-fall at course distance s: how much the ground (and the
  // trail with it) rises per metre to the rider's right. 0 on a road.
  float crossFall(float s) const;
  // The trail's mud (core/mud.h planMud), a value per metre of road, set
  // once by buildStage before the scenery: how muddy (0..1) and the level
  // of the water standing in it (world y; -1e9: none) at course distance s.
  void setMud(MudPlan plan) { mud_ = std::move(plan); }
  float mudAt(float s) const;
  float poolLevelAt(float s) const;
  // Puddles' still, muddy water (trailSurface), drawn in the water's pass.
  void addPuddles(const Soup& water);
  Vector3 normalAt(float x, float z) const;
  bool inside(float x, float z, float margin = 0) const;
  float cell() const { return cell_; }  // the grid's spacing

  Landform form;  // what the road passes through: see landform.h
  Coastline coast;  // the coastline, on a cliff-path stage
  // The waterfalls by the road, planned with the land before anything is
  // put on it (planFalls, scenery.h): their channels are cut by then.
  struct FallPlan {
    std::vector<Vector3> path;  // down the steep ground, top first
    Vector3 foot{}, dir{};      // its pool's middle; the way it runs (level, unit)
    float poolR = 0;            // the pool's radius
    float half = 0;             // half the water's width at the top (0: a stream's, as it comes)
    float roadS = 0;            // the road nearest the pool, where the water crosses it
    float side = 1;             // which side of the road the fall is (+1: right)
    bool culvert = false;       // under the road through a pipe (else across a trail: a ford)
    bool crosses = true;        // its brook crosses the road (else it drains away from it)
    std::vector<std::vector<Vector3>> streams;  // its brook's line(s), from the pool
  };
  std::vector<FallPlan> fallPlans;
  float minX, maxX, minZ, maxZ;  // the block's extent
  float baseY, peakY, waterY;
  float snowLine, treeLine;
  bool frozen = false;      // the lakes are ice
  bool smooth = false;      // built with smooth shading (the shader is told, per draw)
  Cone volcano, farVolcano;  // on the block where there is room, and one out at sea (volcanic island only)
  std::vector<Tile> tiles;  // after upload()
  std::vector<Tile> skirt;  // the land beyond the block, after upload()
  // How far the land goes on past the block's edges, and the haze that
  // hides where it stops: by distance from the block's centre, the land
  // starts to fade at horizonStart and is gone by horizonEnd.
  float reach = 0, horizonStart = 0, horizonEnd = 0, centreX = 0, centreZ = 0;
  Mesh water{};             // after upload()

  // A point of a bridge's stream down its gully (see gullyLine).
  struct GullyPt {
    Vector3 p;
    float half, floor;
  };

 private:
  void mapFall(const std::vector<Vector2>& line, float half, Vector2 o);
  void buildRivers(const struct Biome& B);
  void gullyStreams(const struct Biome& B, uint32_t seed);
  // A bridge's stream: its line down the gully (the stretch the bridge is
  // on), with the floor's height at each point, and which point is under
  // the bridge. uncut: the gully not yet cut into h_ (take it off here).
  bool gullyLine(size_t bi, uint32_t seed, bool uncut, std::vector<GullyPt>* line, size_t* mid) const;
  // Channels: their cut, and for each grid cell the (up to two) channels
  // near it, as channel << 20 | its nearest point (-1: none).
  struct Cut {
    std::vector<Vector3> p;  // y: the water's surface
    std::vector<float> H, Bk, wd, cut;
    std::vector<float> BkL;  // the banks' width on the left (Bk: the right, looking downstream)
  };
  std::vector<Cut> cuts_;
  std::vector<Channel> chans_;
  std::vector<int32_t> cutA_, cutB_;
  std::vector<float> hc_;          // the grid's heights as drawn (sunk under the channels)
  std::vector<Color> vc_;          // each grid vertex's colour and material as drawn
  std::vector<uint8_t> vm_;
  std::vector<Vector3> vn_;        // each grid vertex's normal as drawn (smooth land only)
  std::vector<float> vu_;          // and its texture u (2 + height over the water)
  // The drawn triangle over (x, z): its three grid vertices and (x, z)'s
  // weights on them. False off the block.
  bool triangleAt(float x, float z, size_t k[3], float l[3]) const;
  float halfW_ = 0;
  // The channel's ground at (x, z), where the land without it would be at
  // S: the lowest of every channel's there (S where there's none). Its
  // nearness (channelAt) and water level too.
  float carved(float x, float z, float S, float* near = nullptr, float* waterY = nullptr, float* outer = nullptr,
               float* fromEdge = nullptr, float* bankWidth = nullptr) const;
  float surfaceOn(const std::vector<float>& h, float x, float z) const;
  int nx_, nz_;
  float cell_;
  std::vector<float> h_, d_, s_, g_, r_, rl_;
  // Worn by the weather (erosion.h): -1 on a spur's crest .. 1 down a gully, 0 unworn.
  std::vector<float> crease_;
  // Across a coast (cliffs): -1 inland of the trail, 0..1 from the trail
  // out to the cliff edge, 2 + the beach (0..1) past it.
  std::vector<float> cz_;
  std::vector<float> rw_;  // a river's water level, where one is near (-FLT_MAX: none)
  std::vector<float> vx_, vz_;  // each grid vertex where it was drawn (nudged sideways)
  std::vector<uint8_t> flip_;   // which way each cell was split
  std::vector<Color> gc_;     // groundAt: a cell's colour and material
  std::vector<uint8_t> gm_;
  std::vector<float> fall_;  // a trail's cross-fall, a value per metre of road (crossFall)
  float lead_ = 0;
  MudPlan mud_;
  TrailEarth earth_;
  const Road* earthRoad_ = nullptr;
  std::vector<uint8_t> earthNear_;  // per grid cell: whether any earthwork reaches into it
  // Tiles big enough that drawing them is few calls: the land is cheap per
  // vertex (no cut-outs, no pixel shader in the shadow maps) but was 900 of
  // the Alpine summit's 1,700 scene draws at 64 m and 1 km, doubled again
  // by the depth pre-pass. (128 m: ~2.5k vertices a tile; the skirt's 4 km:
  // ~2k, it being coarse.)
  TiledSoup soup_{128};
  TiledSoup skirt_{4096};
  Soup waterSoup_;
  size_t waterSheet_ = 0;
  float sample(const std::vector<float>& v, float x, float z) const;
};

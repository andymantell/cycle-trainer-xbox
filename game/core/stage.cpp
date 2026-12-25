#include "stage.h"
#include "stage_view.h"
#include "fauna.h"
#include "load_log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "biome.h"
#include "weather.h"
#include "line_choice.h"
#include "obstacle.h"
#include "place.h"
#include "paths.h"
#include "threads.h"
#include "trail_wear.h"

void Stage::queueAll() {
  if (queued_) return;
  queued_ = true;
  const std::vector<int> ground = groundLayers(courseGround(course));
  WantGround(ground.data(), int(ground.size()));
  terrain->queueUpload(queue_);
  scenery.queueUpload(queue_);
}

bool Stage::uploadSome(long budget) {
  if (uploaded) return true;
  queueAll();
  auto t0 = std::chrono::steady_clock::now();
  uploadVerts += queue_.run(budget);
  uploadFrames++;
  uploadWorstMs = std::max(uploadWorstMs, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count());
  // Done once its meshes are up and the plant atlases they use are in (with
  // no budget, waited for; else read while the frames go on).
  uploaded = queue_.done() && SettleMeshes(budget <= 0);
  return uploaded;
}

bool Stage::uploadFor(float ms) {
  if (uploaded) return true;
  queueAll();
  auto t0 = std::chrono::steady_clock::now();
  uploadVerts += queue_.runFor(ms);
  uploadFrames++;
  uploadWorstMs = std::max(uploadWorstMs, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count());
  uploaded = queue_.done() && SettleMeshes(false);  // (as uploadSome)
  return uploaded;
}

void Stage::upload() { uploadSome(0); }

void Stage::uploadOnAllCores() {
  if (uploaded) return;
  queueAll();
  auto t0 = std::chrono::steady_clock::now();
  uploadVerts += queue_.runAllOn(backgroundThreads() + 1);
  uploadFrames++;
  uploadWorstMs = std::max(uploadWorstMs, std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count());
  SettleMeshes();  // (the plant atlases its meshes use, before it is drawn)
  uploaded = true;
}

Stage::~Stage() { landStreamed(); }

long Stage::landStreamed() {
  if (!streaming_.valid()) return 0;
  long n = 0;
  for (Streamed& r : streaming_.get()) {
    r.tile->mesh = r.mesh;
    n += r.mesh.vertexCount;
  }
  inFlight_.clear();
  nearResident += n;
  return n;
}

long Stage::streamNear(Vector3 f, long budget, float scale, bool async) {
  if (!uploaded) return 0;
  // The streaming thread's last batch, once it's done (or now, if this
  // call does the work itself): in place before the near/far check below,
  // which frees what the rider has already gone past.
  if (streaming_.valid() && (!async || streaming_.wait_for(std::chrono::seconds(0)) == std::future_status::ready))
    landStreamed();
  auto dist = [&](const Tile& t) {
    float dx = std::max({t.box.min.x - f.x, 0.0f, f.x - t.box.max.x}), dz = std::max({t.box.min.z - f.z, 0.0f, f.z - t.box.max.z});
    return std::sqrt(dx * dx + dz * dz);
  };
  auto flying = [&](const Tile* t) { return std::find(inFlight_.begin(), inFlight_.end(), t) != inFlight_.end(); };
  std::vector<std::pair<float, Tile*>> want;
  for (auto& t : scenery.tiles) {
    float d = dist(t);
    if (t.mesh.gpu && d > kStreamOut * scale) {
      nearResident -= t.mesh.vertexCount;
      UnloadMesh(t.mesh);
      t.mesh = Mesh{};
    } else if (!t.mesh.gpu && t.nearSrc && d < kStreamIn * scale && !flying(&t)) {
      want.push_back({d, &t});
    }
  }
  std::sort(want.begin(), want.end(), [](auto& a, auto& b) { return a.first < b.first; });
  long sent = 0;
  nearPending = 0;
  // On the streaming thread, one batch at a time: making a big tile's GPU
  // buffer on the main thread waited 31 ms behind the next stage's
  // building (Alpine rock roll, tour d1630a7: the last two stalls).
  // (uploadMesh is safe from any thread; the soups are the stage's own,
  // never changed once built.)
  const bool queue = async && !streaming_.valid();
  std::vector<Tile*> batch;
  for (auto& [d, t] : want) {
    long n = long(t->nearCount);
    if ((async && !queue) || (budget > 0 && sent > 0 && sent + n > budget)) {
      nearPending += n;
      continue;
    }
    if (queue) batch.push_back(t);
    else t->mesh = t->nearSrc->upload(t->nearFrom, t->nearCount);
    sent += n;
  }
  if (!batch.empty()) {
    inFlight_ = batch;
    streaming_ = std::async(std::launch::async, [batch] {
      std::vector<Streamed> out;
      out.reserve(batch.size());
      for (Tile* t : batch) out.push_back({t, t->nearSrc->upload(t->nearFrom, t->nearCount)});
      return out;
    });
  } else if (!async) {
    nearResident += sent;
  }
  return sent;
}

void Stage::unload() {
  landStreamed();  // (and freed below with the rest)
  if (!queued_) return;
  queue_.clear();
  terrain->unload();
  scenery.unload();
  queued_ = uploaded = false;
  nearPending = -1;
  nearResident = 0;
  uploadFrames = 0;
  uploadVerts = 0;
  uploadWorstMs = 0;
}

// An invented place's other trails that come onto the stage's land (Road::paths).
static void addPaths(Stage& st) {
  const Course& c = st.course;
  const Terrain& t = *st.terrain;
  for (const std::vector<Vector2>& line : c.place->others) {
    std::vector<Vector3> run;
    auto flush = [&] {
      if (run.size() > 4) st.road.addPath(run);
      run.clear();
    };
    for (const Vector2& p : line) {
      const float x = p.x - c.placeX, z = p.y - c.placeZ;
      // (Not where it's this very trail: the run-in and run-out.)
      const bool same = t.inside(x, z, 4) && t.roadDistAt(x, z) < 0.25f;
      if (!t.inside(x, z, 4) || same || t.onChannel(x, z)) flush();
      else run.push_back({x, t.landAt(x, z), z});
    }
    flush();
  }
}

std::unique_ptr<Stage> buildStage(Course course, int index, bool trim, float density, bool smooth) {
  auto t0 = std::chrono::steady_clock::now();
  const std::string tag = "stage " + std::to_string(index + 1) + " ";
  auto st = std::make_unique<Stage>();
  st->index = index;
  st->course = std::move(course);
  st->road = buildRoad(st->course, 160, 160);
  // Straight over the bridges before the land is shaped round the road.
  const Landform plan = planLandform(st->course, st->road, terrainCell(st->road, st->course.length));
  straightenBridges(st->road, plan);
  st->terrain = std::make_unique<Terrain>(st->course, st->road, smooth, &plan);
  loadMark(tag + "road and land");
  // A trail's obstacles: placed once the land says where the bridges and
  // villages are, built by the scenery on the trail as it lies, and only
  // then is the riding line lifted over them.
  addObstacles(st->course, planObstacles(st->course, st->road, st->terrain->form));
  // (The waterfalls cut their pools and brooks into the land before
  // anything is put on it.)
  planFalls(st->course, st->road, *st->terrain);
  dipFords(st->road, *st->terrain);
  // (A trail's berms and jumps, heaped on the land as it now is.)
  if (gTrailNew) st->terrain->setEarth(planEarth(st->course, st->road, st->terrain->form), st->road);
  if (st->course.place) addPaths(*st);
  if (gTrailNew) planWays(st->course, st->road, *st->terrain);
  // (Where the trail's mud lies: low, level, shaded, by the streams.)
  st->terrain->setMud(planMud(st->course, st->road, *st->terrain));
  loadMark(tag + "obstacles, falls, mud");
  stopIfCalledOff();
  st->scenery = buildScenery(st->course, st->road, *st->terrain, trim, density);
  loadMark(tag + "scenery");
  stopIfCalledOff();
  for (const Scenery::Fall& f : st->scenery.falls) {
    st->terrain->addFall(f.strands, f.lips, f.foot, biome(st->course.biome).waterTop);
    st->terrain->addFallRock(f.top, f.foot, biome(st->course.biome).rockA);
  }
  st->terrain->addPuddles(st->scenery.puddles);
  st->scenery.puddles = {};
  for (const Scenery::Steam& s : st->scenery.steam) st->terrain->addSteam(s.base, s.r, s.h, s.lean);
  liftRoad(st->road, st->course, &st->terrain->form);
  // Over the berms' feet, and the rocks of the rock gardens and ledges.
  for (size_t i = 0; i < st->road.pts.size(); i++) st->road.pts[i].pos.y += st->terrain->earth().lift(float(i) - st->road.lead);
  for (const Road::Over& v : st->scenery.rideOver) {
    bool had = false;
    for (Road::Over& w : st->road.over)
      if (std::fabs(w.from - v.from) < 0.5f) w = v, had = true;
    if (!had) st->road.over.push_back(v);
  }
  std::sort(st->road.over.begin(), st->road.over.end(), [](const Road::Over& a, const Road::Over& b) { return a.from < b.from; });
  // (A hollow in the riding line never takes the wheels under the land.)
  // (Nor the worn line's edges, where a stream's skin, not level across
  // the line, reaches under it: the edge of its banks at a ford.)
  if (st->course.bike == Bike::Mtb) {
    const Terrain& t = *st->terrain;
    for (size_t i = 0; i < st->road.pts.size(); i++) {
      RoadPoint& rp = st->road.pts[i];
      rp.pos.y = std::max(rp.pos.y, t.heightAt(rp.pos.x, rp.pos.z) + 0.01f);
      if (!t.inside(rp.pos.x, rp.pos.z) || !t.onChannel(rp.pos.x, rp.pos.z)) continue;
      const float fall = t.crossFall(float(i) - st->road.lead);
      for (float o : {-0.25f, 0.25f}) rp.pos.y = std::max(rp.pos.y, t.heightAt(rp.pos.x + rp.right.x * o, rp.pos.z + rp.right.z * o) - fall * o + 0.01f);
    }
  }
  st->sound = buildSoundscape(st->course, st->road, *st->terrain, st->scenery);
  st->windWay = stageWindWay(*st);
  st->wind = buildWindMap(*st->terrain, st->scenery.treeSpots, st->windWay);
  st->sky = buildSkyMap(*st->terrain);
  st->scenery.noteStanding(*st->terrain);
  st->scenery.noteGround();
  st->scenery.treeSpots = {};  // (only the sound and the wind wanted them)
  loadMark(tag + "finishing, soundscape");
  st->buildMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return st;
}

std::future<std::unique_ptr<Stage>> buildStageAsync(Course course, int index, float density, bool smooth) {
  return std::async(std::launch::async, [c = std::move(course), index, density, smooth]() mutable {
    lowerThisThread();  // (the stage ahead: never at the frame's expense)
    std::unique_ptr<Stage> s = buildStage(std::move(c), index, true, density, smooth);
    // Sent to the GPU here too, off the main thread: packing and welding
    // the vertices cost the Xbox's update 4-7 ms a frame for the whole ride
    // when it was done a slice a frame there (tour f7786d3). Every job only
    // touches this stage, and uploadMesh is safe on any thread (its scratch
    // is per thread, the mesh table locked, the D3D12 device free-threaded).
    if (s) {
      readyWildlife(*s);
      LoadTimer t("stage " + std::to_string(index + 1) + " upload (builder thread)");
      s->upload();
    }
    return s;
  });
}

std::string colName(unsigned seed) {
  // Invented names, kept to plain ASCII (the HUD font has no accents).
  static const char* kFirst[] = {"Col des", "Col du", "Passo dello", "Col de la", "Colle del", "Col d'"};
  static const char* kSecond[][6] = {
      {"Marmottes", "Aigles", "Sapins", "Trois Lacs", "Vaches", "Chamois"},
      {"Loup", "Lac Vert", "Grand Pin", "Rocher Blanc", "Mont Doux", "Vent"},
      {"Stambecco", "Larice", "Scoiattolo", "Sole", "Falco", "Ghiaccio"},
      {"Croix", "Combe", "Bergerie", "Source", "Cascade", "Marmotte"},
      {"Lupo", "Cervo", "Aquila", "Pino", "Lago", "Vento"},
      {"Arpette", "Aiguille", "Alpage", "Ombre", "Ours", "Orage"},
  };
  unsigned a = seed % 6, b = (seed / 6) % 6;
  std::string first = kFirst[a];
  return first + (first.back() == '\'' ? "" : " ") + kSecond[a][b];
}

Journey::Journey(const WorkoutSpec& spec, bool classic_) : stream(spec), classic(classic_) {
  // A real place picked as the scenery: its route, whatever the ride.
  if (const Route* real = sceneryRoute(spec.scenery)) {
    route = real;
    elevation = route->stages.front().startElevation;
    return;
  }
  if (!classic) return;
  route = findRoute(spec.route.empty() ? kFirstRoute : spec.route);
  if (!route && !routes().empty()) route = &routes().front();
  if (route) elevation = route->stages.front().startElevation;
}

float Journey::finishAt() const {
  return route ? route->length() : 0;
}

Course Journey::nextCourse() {
  Course c;
  if (route && leg < int(route->stages.size())) {
    c = route->stages[size_t(leg)];
    legs.push_back(leg);
    leg = c.plan.finish >= 0 ? int(route->stages.size()) : c.plan.forks.empty() ? leg + 1 : c.plan.forks.front().stage;
  } else {
    unsigned seed = stream.spec().seed + unsigned(built) * 1013u;
    Bike bike = Bike(stream.spec().bike);
    std::vector<Segment> segs = stream.nextStage(3000);
    if (bike == Bike::Mtb) segs = trailify(segs, seed);
    c = makeCourse("", segs, elevation, seed);
    // (After a real place's route, its country carries on.)
    c.biome = sceneryRoute(stream.spec().scenery) ? route->biome() : stageBiome(stream.spec().scenery, stream.spec().seed, built);
    c.name = c.isClimb() ? (c.biome == BiomeId::Alpine ? colName(seed) : climbName(c.biome, seed))
                         : (stream.spec().title.empty() ? std::string(modeName(stream.spec().mode)) : stream.spec().title) + "  \xC2\xB7  " + biome(c.biome).name;
  }
  c.weather = uint8_t(stageWeather(stream.spec().weather, c.biome, stream.spec().seed, built));
  // (A real place's trail is ridden on the bike it's for: the menu picks it too.)
  c.bike = sceneryRoute(stream.spec().scenery) ? route->bike : Bike(stream.spec().bike);
  c.roadWidth = bikeWidth(c.bike);
  c.obstacleLevel = c.bike == Bike::Mtb ? std::clamp(stream.spec().obstacles, 0, 2) : 0;
  elevation = c.startElevation + c.heightAt(c.length);
  built++;
  return c;
}

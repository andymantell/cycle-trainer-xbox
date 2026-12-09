#include "tour.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "biome.h"
#include "weather.h"
#include "noise.h"
#include "obstacle.h"
#include "stage.h"

const std::vector<TourLeg>& tourLegs() {
  // Seeds picked (with the tour test) so each leg has something to see:
  // a river, a bridge or a village as well as its obstacles where it can.
  static const std::vector<TourLeg> kLegs = {
      {BiomeId::Alpine, Bike::Mtb, Mode::Rolling, 7},    {BiomeId::Autumn, Bike::Mtb, Mode::Rolling, 6},
      {BiomeId::Canyon, Bike::Mtb, Mode::Rolling, 5},    {BiomeId::Winter, Bike::Mtb, Mode::Rolling, 8},
      {BiomeId::Coast, Bike::Mtb, Mode::Rolling, 8},      {BiomeId::Tuscany, Bike::Mtb, Mode::Rolling, 6},
      {BiomeId::Moor, Bike::Mtb, Mode::Rolling, 4},       {BiomeId::Dunes, Bike::Mtb, Mode::Rolling, 8},
      {BiomeId::Volcano, Bike::Mtb, Mode::Rolling, 2},    {BiomeId::Rainforest, Bike::Mtb, Mode::Rolling, 4},
      {BiomeId::Savanna, Bike::Mtb, Mode::Rolling, 8},   {BiomeId::Fjord, Bike::Mtb, Mode::Rolling, 7},
      {BiomeId::Provence, Bike::Mtb, Mode::Rolling, 4},   {BiomeId::Sakura, Bike::Mtb, Mode::Rolling, 4},
      {BiomeId::CoastPath, Bike::Mtb, Mode::Rolling, 3},  {BiomeId::Spring, Bike::Mtb, Mode::Rolling, 6},
      // The road's own: US road paint and furniture in the canyon, and an
      // Alpine col to its summit.
      {BiomeId::Canyon, Bike::Road, Mode::Rolling, 2},    {BiomeId::Alpine, Bike::Road, Mode::Climb, 9},
  };
  return kLegs;
}

float tourMinutes() {
  // Most legs find four or five stops, and each stage takes a moment to swap in.
  return float(tourLegs().size()) * (4.5f * kTourDwell + 2) / 60.0f;
}

WorkoutSpec tourSpec(const TourLeg& leg) {
  WorkoutSpec s = defaultSpec(leg.mode);
  s.seed = leg.seed;
  s.bike = int(leg.bike);
  s.scenery = int(leg.biome) + 1;
  s.weather = 1 + int(WeatherKind::Fair);  // (timed: the same light every run)
  s.obstacles = kObstaclesFull;
  return s;
}

Course tourCourse(const TourLeg& leg) {
  Journey j(tourSpec(leg), false);
  // A climb's col is on its second stage; everything else, the first.
  if (leg.mode == Mode::Climb) j.nextCourse();
  return j.nextCourse();
}

namespace {
const char* settingWhat(Setting k, bool trail) {
  switch (k) {
    case Setting::Balcony: return trail ? "Trail cut across a hillside" : "Balcony road across a hillside";
    case Setting::Gorge: return "Through a gorge";
    case Setting::Ridge: return "Along a ridge";
    case Setting::Woods: return "Through the woods";
    case Setting::Village: return "Through a village";
    default: return "Open country";
  }
}
}  // namespace

std::vector<TourStop> tourStops(const Stage& st, std::vector<int>* shown) {
  const Course& c = st.course;
  const Landform& form = st.terrain->form;
  const bool trail = c.bike == Bike::Mtb;
  // Room to ride up to each, and past it before the stage ends.
  const float lo = kTourLead + 20, hi = c.length - 200;
  std::vector<TourStop> found;
  auto add = [&](float s, const std::string& what) {
    if (s < lo || s > hi) return false;
    for (const TourStop& t : found)
      if (std::fabs(t.s - s) < 120) return false;  // (one thing at a time)
    found.push_back({s, what});
    return true;
  };
  // What's rarest first, so it gets a place before the cap.
  if (c.isClimb()) add(c.summitAt() - 60, "Over the summit");
  for (const Bridge& b : form.bridges) {
    if (add(b.from - 10, trail ? "Trail bridge over a stream" : "Bridge over a stream")) break;
  }
  for (const River& r : form.rivers) {
    if (add(std::min(r.from + 80, r.to - 40), "Beside a river")) break;
  }
  // Mud on a trail in the wet biomes (core/mud.h): the deepest stretch,
  // with water standing in it if there is one.
  if (trail) {
    float best = 0.5f, at = -1;
    for (float s = lo; s < hi; s += 2) {
      const float m = st.terrain->mudAt(s) + (st.terrain->poolLevelAt(s) > -1e8f ? 0.5f : 0.0f);
      if (m > best) best = m, at = s;
    }
    if (at > 0) add(at - 8, "A muddy stretch");
  }
  for (const Scenery::Fall& f : st.scenery.falls) {
    if (add(st.terrain->roadSAt(f.foot.x, f.foot.z) - 15, "A waterfall")) break;
  }
  for (const Scenery::Shrine& sh : st.scenery.shrines) {
    if (add(st.terrain->roadSAt(sh.pos.x, sh.pos.z) - 15, sh.pagoda ? "A pagoda" : "A temple")) break;
  }
  // Through a gateway in a dry-stone wall (walls.h): the first well into the stage.
  for (float g : st.scenery.wallGates)
    if (add(g - 18, trail ? "Through a gateway in a stone wall" : "Through a stone wall")) break;
  if (!st.scenery.herds.empty()) add(st.terrain->roadSAt(st.scenery.herds[0].x, st.scenery.herds[0].z) - 20, "Animals grazing");
  // The trail's obstacles: kinds not seen yet on the tour first.
  if (trail) {
    std::vector<int> seen = shown ? *shown : std::vector<int>{};
    for (int pass = 0; pass < 2; pass++) {
      int added = 0;
      for (const Obstacle& o : c.obstacles) {
        const int k = int(o.kind);
        const bool isNew = std::find(seen.begin(), seen.end(), k) == seen.end();
        if (pass == 0 && !isNew) continue;
        if (add(o.at - 6, obstacleName(o.kind))) {
          if (isNew) seen.push_back(k);
          if (++added == 2) break;
        }
      }
      if (added) break;
    }
    if (shown) *shown = seen;
  }
  // A stretch of each kind of place.
  for (Setting k : {Setting::Village, Setting::Gorge, Setting::Woods, Setting::Balcony, Setting::Ridge})
    for (const Stretch& s : form.stretches)
      if (s.kind == k && add(s.from + 40, settingWhat(k, trail))) break;
  if (found.size() > size_t(kTourMaxStops)) found.resize(size_t(kTourMaxStops));
  if (found.empty()) found.push_back({std::clamp(c.length / 3, lo, std::max(lo, hi)), "Open country"});
  std::sort(found.begin(), found.end(), [](const TourStop& a, const TourStop& b) { return a.s < b.s; });
  return found;
}

std::vector<TourStop> tourStretches(const Stage& st) {
  const bool trail = st.course.bike == Bike::Mtb;
  std::vector<TourStop> out;
  for (const Stretch& s : st.terrain->form.stretches)
    if (s.kind != Setting::Open) out.push_back({std::clamp(s.from + 40, 0.0f, st.course.length - 1), settingWhat(s.kind, trail)});
  std::sort(out.begin(), out.end(), [](const TourStop& a, const TourStop& b) { return a.s < b.s; });
  return out;
}

std::vector<std::string> tourText(const std::vector<TourTiming>& t, bool finished) {
  std::vector<std::string> out;
  out.push_back(std::string("scenery tour") + (finished ? "" : " (stopped part way)"));
  std::vector<float> allFrames;
  // Each leg's stops, then the leg as a whole (the stats' frames pooled by weight).
  for (size_t i = 0; i < t.size();) {
    size_t j = i;
    double ms = 0, gpu = 0;
    int frames = 0, gpuN = 0;
    float worst = 0;
    while (j < t.size() && t[j].leg == t[i].leg) {
      const BenchStats& s = t[j].stats;
      out.push_back("  " + t[j].leg + ", " + t[j].what + ": " + benchLine(s));
      ms += double(s.avgMs) * s.frames, frames += s.frames, worst = std::max(worst, s.worstMs);
      if (s.gpuMs >= 0) gpu += double(s.gpuMs) * s.frames, gpuN += s.frames;
      j++;
    }
    char b[160];
    if (frames > 0) {
      const float avg = float(ms / frames);
      int n = std::snprintf(b, sizeof b, "%s: %.0f fps   %.1f ms average   worst %.1f ms", t[i].leg.c_str(), 1000 / avg, avg, worst);
      if (gpuN > 0) std::snprintf(b + n, sizeof b - size_t(n), "   GPU %.1f ms", float(gpu / gpuN));
      out.push_back(b);
    }
    i = j;
  }
  return out;
}

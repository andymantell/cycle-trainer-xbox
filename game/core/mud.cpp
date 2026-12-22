#include "mud.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "biome.h"
#include "noise.h"
#include "obstacle.h"
#include "scenery.h"
#include "terrain.h"

bool gMudOn = true;

float biomeMud(BiomeId id) {
  switch (id) {
    case BiomeId::Rainforest: return 1.0f;   // rain most afternoons, clay under the litter
    case BiomeId::Moor: return 0.95f;        // peat: it never really dries
    case BiomeId::Autumn: return 0.9f;       // English woods in the wet half of the year
    case BiomeId::Spring: return 0.7f;       // drying out, still wet in the hollows
    case BiomeId::Fjord: return 0.65f;
    case BiomeId::CoastPath: return 0.5f;    // Cornish clay where the path dips
    case BiomeId::Coast: return 0.45f;       // the British seaside's lanes and paths
    case BiomeId::Alpine: return 0.4f;       // by the streams and in the spruce woods
    case BiomeId::Sakura: return 0.35f;
    case BiomeId::Tuscany: return 0.25f;
    case BiomeId::Savanna: return 0.15f;     // only where water lies, the red earth
    case BiomeId::Provence: return 0.12f;
    default: return 0.0f;                    // desert, red rock, snow, dunes, ash, the city
  }
}

float trailBase(const Course& c, const Road& road, const Terrain& t, size_t i) {
  const Vector3 p = road.pts[i].pos;
  return t.heightAt(p.x, p.z) + kTrailFlush + trailRough(c, float(i) - road.lead, &t.form);
}

MudPlan planMud(const Course& c, const Road& road, const Terrain& t) {
  MudPlan out;
  const size_t n = road.pts.size();
  out.wet.assign(n, 0.0f);
  out.pool.assign(n, -1e9f);
  const float most = biomeMud(c.biome);
  if (c.bike != Bike::Mtb || most <= 0 || n < 16 || !gMudOn) return out;
  const Landform& F = t.form;
  const uint32_t seed = c.seed + 7717;
  const bool english = englishWoods(c.biome);
  // Ground that's wet in the open too: blanket peat, a fjord's boggy
  // flats, a rainforest's floor.
  const float soak = c.biome == BiomeId::Moor ? 0.8f : c.biome == BiomeId::Fjord ? 0.45f : c.biome == BiomeId::Rainforest ? 0.6f : 0.0f;

  // The line's own height, without its lumps (the hollows that matter are
  // a few metres long and more, not a stone's).
  std::vector<float> y(n);
  for (size_t i = 0; i < n; i++) y[i] = t.heightAt(road.pts[i].pos.x, road.pts[i].pos.z);
  // Running sums for the mean height over a window either side.
  std::vector<double> sum(n + 1, 0.0);
  for (size_t i = 0; i < n; i++) sum[i + 1] = sum[i] + y[i];
  auto mean = [&](long i, long r) {
    const long a = std::max(0L, i - r), b = std::min(long(n) - 1, i + r);
    return float((sum[size_t(b) + 1] - sum[size_t(a)]) / double(b - a + 1));
  };

  // Where streams cross the trail: fords and the brooks from the falls,
  // and any gully stream's channel the trail goes through.
  std::vector<float> crossings;
  for (const Terrain::FallPlan& f : t.fallPlans)
    if (f.crosses && !f.culvert) crossings.push_back(f.roadS);
  for (const Terrain::Channel& ch : t.channels()) {
    float best = 1e9f, at = 0;
    for (const Vector3& p : ch.pts)
      if (float d = t.roadDistAt(p.x, p.z); d < best) best = d, at = t.roadSAt(p.x, p.z);
    if (best < 3) crossings.push_back(at);
  }
  // And the streams under the bridges: their banks, not the deck.
  for (const Bridge& b : F.bridges) crossings.push_back(b.from), crossings.push_back(b.to);

  std::vector<float> raw(n, 0.0f);
  for (size_t i = 0; i < n; i++) {
    const float s = float(i) - road.lead;
    const Vector3 p = road.pts[i].pos;
    if (!t.inside(p.x, p.z, 2.5f)) continue;
    // A dip: how far the line here lies under its mean over ~25 m either
    // side (centimetres count: a path's puddles sit in hollows you'd hardly
    // see in the land), and under its nearer neighbours.
    const float dip = mean(long(i), 25) - y[i];
    const float local = mean(long(i), 6) - y[i];
    const float hollow = smoothstep(0.01f, 0.2f, dip) * 0.65f + smoothstep(0.0f, 0.03f, local) * 0.35f;
    // Level ground holds its water; a slope runs it off (and is the firm part).
    const long a = std::max(0L, long(i) - 3), b = std::min(long(n) - 1, long(i) + 3);
    const float grade = std::fabs(y[size_t(b)] - y[size_t(a)]) / float(b - a);
    const float level = 1.0f - smoothstep(0.025f, 0.09f, grade);
    // A stream crossing: its banks trodden into a wallow for a few metres
    // either side, the mud thinning out over twenty or so.
    float cross = 0;
    for (float cs : crossings) cross = std::max(cross, 1.0f - smoothstep(3.0f, 22.0f, std::fabs(s - cs)));
    // A stream's gully, or a river's bank, close by: wet ground.
    const float damp = std::max(t.gullyAt(p.x, p.z), t.riverAt(p.x, p.z) * 0.6f);
    // Shade: under trees the ground doesn't dry between rains.
    float shade = F.weight(Setting::Woods, s);
    if (c.biome == BiomeId::Rainforest) shade = 1;
    else if (english) shade = std::max(shade, smoothstep(0.25f, 0.6f, autumnWoods(p.x, p.z, c.seed)));
    // Open ridges and village lanes dry out (and a lane is metalled).
    const float open = F.weight(Setting::Ridge, s) + F.weight(Setting::Village, s);
    // Where the water comes from (a hollow, a stream, wet ground about,
    // or on a moor the level peat itself), and how long it stays (shade,
    // level ground).
    const float source = hollow + 0.9f * cross + 0.4f * damp + 0.45f * soak * level;
    const float keep = (0.35f + 0.65f * std::max(shade, soak)) * (0.4f + 0.6f * level);
    float w = source * keep;
    // Not every hollow: some drain, some are stony (a slow wander, so a
    // run of hollows doesn't all go the same way).
    w *= 0.75f + 0.4f * noise2(s / 60.0f, 2.5f, seed);
    w *= 1.0f - 0.8f * std::min(1.0f, open);
    raw[i] = std::clamp(w, 0.0f, 1.2f);
  }
  // Stretches with soft ends: the worst of a wallow spreads a few metres
  // each way (riders carry it, and skirt round it), then fades.
  std::vector<float> spread(n, 0.0f);
  for (size_t i = 0; i < n; i++) {
    float m = 0;
    for (long j = std::max(0L, long(i) - 3); j <= std::min(long(n) - 1, long(i) + 3); j++) m = std::max(m, raw[size_t(j)]);
    spread[i] = m;
  }
  for (size_t i = 0; i < n; i++) {
    float acc = 0;
    int k = 0;
    for (long j = std::max(0L, long(i) - 4); j <= std::min(long(n) - 1, long(i) + 4); j++) acc += spread[size_t(j)], k++;
    // (Only past a threshold: a faint score is firm ground, not a smear of mud everywhere.)
    out.wet[i] = most * smoothstep(0.25f, 0.6f, acc / float(k));
  }
  // None on a bridge's deck, an obstacle (its own build), or right at a
  // ford's water (the water is the ford's).
  for (size_t i = 0; i < n; i++) {
    const float s = float(i) - road.lead;
    if (F.bridgeAt(s, 1.5f) || obstacleAt(c, s, 1.5f) || t.earth().lift(s) > 0.02f || t.onChannel(road.pts[i].pos.x, road.pts[i].pos.z)) out.wet[i] = 0;
  }

  // Standing water: in the wettest stretches, at the bottom of each dip in
  // the trail's surface, filled to a few centimetres and lying level as far
  // as that level reaches each way (so its shore is wherever the trail
  // rises out of it). Not on a slope, nor across a hillside's fall.
  std::vector<float> base(n);
  for (size_t i = 0; i < n; i++) base[i] = trailBase(c, road, t, i);
  // (None in an obstacle's run-in or just past it: the trail is steepened
  // up to it there (kObstacleLead), so the dip at the run-in's foot filled
  // as a puddle right up to the logs, and its water lay over the approach
  // and mirrored the obstacle, ghostly shapes on the trail (Xbox, Autumn
  // woods, 2026-12-09).)
  std::vector<char> noPool(n, 0);
  for (const Obstacle& o : c.obstacles)
    for (float s = o.at - kObstacleLead - 3; s <= o.at + o.length + 4; s += 1) {
      const long i = long(std::lround(s + road.lead));
      if (i >= 0 && i < long(n)) noPool[size_t(i)] = 1;
    }
  for (size_t i = 2; i + 2 < n; i++) {
    const float w = out.wet[i];
    if (w < 0.55f * most || w < 0.35f) continue;
    if (std::fabs(t.crossFall(float(i) - road.lead)) > 0.06f) continue;
    // The lowest point within a couple of metres.
    bool lowest = true;
    for (long j = long(i) - 2; j <= long(i) + 2 && lowest; j++)
      if (j != long(i) && base[size_t(j)] < base[i]) lowest = false;
    if (!lowest || out.pool[i] > -1e8f || noPool[i]) continue;
    const float fill = (0.035f + 0.05f * w) * (0.6f + 0.6f * hash01(int(i), 3, seed));
    const float level = base[i] + fill;
    // As far as it reaches (and no further than a good puddle's length).
    long a = long(i), b = long(i);
    while (a > 0 && long(i) - a < 9 && base[size_t(a - 1)] < level && out.wet[size_t(a - 1)] > 0.2f && !noPool[size_t(a - 1)]) a--;
    while (b + 1 < long(n) && b - long(i) < 9 && base[size_t(b + 1)] < level && out.wet[size_t(b + 1)] > 0.2f && !noPool[size_t(b + 1)]) b++;
    if (b - a < 1) continue;  // (a pothole's worth: the ruts' own sheen is enough)
    for (long j = a; j <= b; j++) out.pool[size_t(j)] = std::max(out.pool[size_t(j)], level);
  }
  return out;
}

float Terrain::mudAt(float s) const {
  if (mud_.wet.empty()) return 0;
  const float f = std::clamp(s + lead_, 0.0f, float(mud_.wet.size() - 1));
  const size_t i = std::min(size_t(f), mud_.wet.size() - 2);
  return mud_.wet[i] + (mud_.wet[i + 1] - mud_.wet[i]) * (f - float(i));
}

float Terrain::poolLevelAt(float s) const {
  if (mud_.pool.empty()) return -1e9f;
  const long i = std::lround(s + lead_);
  if (i < 0 || i >= long(mud_.pool.size())) return -1e9f;
  return mud_.pool[size_t(i)];
}

void Terrain::addPuddles(const Soup& water) {
  if (water.pos.empty()) return;
  waterSoup_.uv.resize(waterSoup_.pos.size(), Vector2{0, 0});
  waterSoup_.pos.insert(waterSoup_.pos.end(), water.pos.begin(), water.pos.end());
  waterSoup_.col.insert(waterSoup_.col.end(), water.col.begin(), water.col.end());
  // (water_ps: 30 marks a puddle's still, muddy water.)
  waterSoup_.uv.insert(waterSoup_.uv.end(), water.pos.size(), Vector2{kPuddleMark, 0});
  if (!waterSoup_.mat.empty()) waterSoup_.mat.resize(waterSoup_.pos.size(), 0);
  if (!waterSoup_.nrm.empty()) waterSoup_.nrm.resize(waterSoup_.pos.size(), Vector3{0, 1, 0});
}

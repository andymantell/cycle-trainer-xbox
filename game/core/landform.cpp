#include "landform.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "biome.h"
#include "noise.h"
#include "place.h"

bool gRivers = true;

const char* settingName(Setting s) {
  switch (s) {
    case Setting::Balcony: return "balcony";
    case Setting::Gorge: return "gorge";
    case Setting::Ridge: return "ridge";
    case Setting::Woods: return "woods";
    case Setting::Village: return "village";
    default: return "open";
  }
}

bool settingFromName(const std::string& name, Setting* out) {
  for (int k = 0; k < kSettings; k++)
    if (name == settingName(Setting(k))) {
      *out = Setting(k);
      return true;
    }
  return false;
}

float settingWeight(BiomeId biome, Setting s) {
  //                                   open balcony gorge ridge woods village
  static const float kW[kBiomeCount][kSettings] = {
      /* Alpine  */ {0, 3.0f, 1.5f, 1.0f, 2.0f, 1.5f},
      /* Autumn  */ {0, 1.5f, 1.0f, 1.0f, 3.0f, 2.0f},
      /* Canyon  */ {0, 2.0f, 4.0f, 1.5f, 0.0f, 0.7f},
      /* Winter  */ {0, 0.8f, 0.3f, 1.5f, 3.0f, 0.8f},  // Lapland: forest trails, over the open fell slopes; a village now and then
      /* Coast   */ {0, 3.0f, 0.0f, 1.5f, 1.5f, 2.5f},  // corniches, and causeways out over the sea
      /* Tuscany */ {0, 1.5f, 0.5f, 3.0f, 1.0f, 2.5f},  // roads along the crests, hill towns
      /* Moor    */ {0, 2.0f, 1.5f, 2.0f, 0.5f, 1.0f},
      /* Dunes   */ {0, 0.8f, 0.0f, 1.5f, 3.0f, 0.0f},  // Schoorl: through the pine woods, along a dune's flank or crest now and then; no gorges in sand, no villages in the reserve
      /* Volcano */ {0, 1.0f, 0.8f, 0.8f, 3.0f, 0.0f},  // Rotorua: forest trails, benched round the hillsides; no villages in the forest
      /* Rainfor.*/ {0, 2.5f, 2.5f, 0.6f, 3.0f, 1.0f},  // under the canopy; cliffs for the falls
      /* Savanna */ {0, 0.0f, 0.0f, 1.5f, 1.0f, 1.0f},  // open plain; a rise for the view, acacia groves
      /* Fjord   */ {0, 3.0f, 0.0f, 1.0f, 1.5f, 2.0f},  // corniches above the water, fishing villages
      /* Provence*/ {0, 1.0f, 0.5f, 2.5f, 0.8f, 2.5f},  // open roads between the fields, hill villages
      /* Sakura  */ {0, 1.5f, 0.6f, 0.8f, 2.5f, 2.0f},  // under the trees by the river, villages
      /* CoastPth*/ {0, 0.0f, 0.0f, 0.0f, 0.45f, 1.0f},  // the cliff top is its own balcony (Terrain::coast); a wooded combe, a cove village
      /* Spring  */ {0, 1.5f, 1.0f, 1.0f, 3.0f, 2.0f},  // as Autumn: the same woods in May
      /* Neon    */ {0, 0.5f, 0.0f, 0.6f, 0.4f, 4.0f},  // streets of shops; a park, a rise over the lights
  };
  return kW[std::clamp(int(biome), 0, kBiomeCount - 1)][std::clamp(int(s), 0, kSettings - 1)];
}

void Bridge::locate(float x, float z, float* along, float* across) const {
  float dx = x - centre.x, dz = z - centre.z;
  *along = dx * dir.x + dz * dir.z;
  *across = -dx * dir.z + dz * dir.x;
}

float Bridge::presence(float along) const {
  return along >= 0 ? 1 - smoothstep(down - 70, down, along) : 1 - smoothstep(up - 70, up, -along);
}

float Bridge::cut(float x, float z) const {
  if (!dug) return 0;
  float along, across;
  locate(x, z, &along, &across);
  if (along > down || along < -up || std::fabs(across) >= half) return 0;
  return depth * (1 - smoothstep(bed, half, std::fabs(across))) * presence(along);
}

bool River::nearest(float x, float z, float reach, float* across, float* waterY, Vector3* flow, float* at) const {
  float best = reach * reach;
  int bi = -1;
  float bt = 0;
  for (size_t i = 0; i + 1 < path.size(); i++) {
    const Vector3 &a = path[i], &b = path[i + 1];
    float ex = b.x - a.x, ez = b.z - a.z, len2 = ex * ex + ez * ez;
    float t = len2 > 0 ? std::clamp(((x - a.x) * ex + (z - a.z) * ez) / len2, 0.0f, 1.0f) : 0.0f;
    float dx = a.x + ex * t - x, dz = a.z + ez * t - z, d2 = dx * dx + dz * dz;
    if (d2 < best) best = d2, bi = int(i), bt = t;
  }
  if (bi < 0) return false;
  const Vector3 &a = path[size_t(bi)], &b = path[size_t(bi) + 1];
  *across = std::sqrt(best);
  *waterY = a.y + (b.y - a.y) * bt;
  if (flow) *flow = Vector3Normalize({b.x - a.x, 0, b.z - a.z});
  if (at) *at = float(bi) + bt;
  return true;
}

float River::along(const std::vector<float>& v, float at) const {
  if (v.empty()) return 0;
  const size_t i = std::min(size_t(std::max(at, 0.0f)), v.size() - 1), j = std::min(i + 1, v.size() - 1);
  return v[i] + (v[j] - v[i]) * std::clamp(at - float(i), 0.0f, 1.0f);
}

// Pools and rapids along a river, and where its bank lies open to the
// trail. A gravel river's rapids come every five to seven of its widths
// (Leopold and Wolman), and most of its fall is in them, the pools between
// all but level.
static void shapeRiver(River& r, const Road& road, uint32_t seed) {
  const size_t n = r.path.size();
  r.rapid.assign(n, 0), r.open.assign(n, 0), r.rise.assign(n, 0), r.back.assign(n, 0);
  auto h = [&](int i, int k) { return hash01(i, k, int(seed) + 4177); };
  std::vector<float> along(n, 0);
  for (size_t i = 1; i < n; i++) along[i] = along[i - 1] + std::hypot(r.path[i].x - r.path[i - 1].x, r.path[i].z - r.path[i - 1].z);
  // Some fall for it all the way: a road all but level gives it none.
  const float fall = r.path.front().y - r.path.back().y, more = std::clamp(0.009f * along[n - 1] - fall, 0.0f, 3.2f);
  for (size_t i = 0; i < n; i++) r.path[i].y += more * (0.4f - along[i] / along[n - 1]);
  const float wide = 2 * r.half;
  size_t a = 0;
  for (int k = 0; a + 2 < n; k++) {
    const float len = wide * (5 + 2 * h(k, 1)), run = std::min(0.5f * len, wide * (1.3f + 1.0f * h(k, 2)));
    size_t b = a;
    while (b + 1 < n && along[b] < along[a] + len) b++;
    // (The rapid's in the last part, over the bar that holds the pool above it up.)
    const float mid = along[a] + len - 0.5f * run - 2;
    std::vector<float> w(b - a + 1, 0);
    float all = 0;
    for (size_t i = a; i <= b; i++) {
      r.rapid[i] = 1 - smoothstep(0.3f, 0.75f, std::fabs(along[i] - mid) / run);
      if (i > a) all += w[i - a] = (along[i] - along[i - 1]) * (0.06f + r.rapid[i] * r.rapid[i]);
    }
    const float y0 = r.path[a].y, y1 = r.path[b].y;
    float got = 0;
    for (size_t i = a + 1; i <= b; i++) got += w[i - a], r.path[i].y = y0 + (y1 - y0) * got / std::max(all, 1e-4f);
    a = b;
  }
  // Which side the trail is, how far above, and where the bank lies open:
  // most of its stretch, with a wooded bank between now and then.
  float side = 0;
  for (size_t i = 0; i < n; i++) {
    const Vector3 p = r.path[i];
    float best = 1e9f, at = 0;
    for (float s = r.from - 110; s <= r.to + 110; s += 4) {
      const Vector3 q = road.at(std::max(0.0f, s)).pos;
      if (const float d = std::hypot(q.x - p.x, q.z - p.z); d < best) best = d, at = s;
    }
    const RoadPoint rp = road.at(std::max(0.0f, at));
    r.rise[i] = rp.pos.y - p.y;
    r.back[i] = std::max(r.half + r.bank, std::min(best - road.width / 2 - 2.5f, 32.0f));
    const Vector3 q = r.path[std::min(i + 1, n - 1)], o = r.path[i ? i - 1 : 0];
    // (Judged where it runs beside the trail: its ends bend off and round.)
    if (at > r.from && at < r.to) side += (q.x - o.x) * (rp.pos.z - p.z) - (q.z - o.z) * (rp.pos.x - p.x) > 0 ? 1.0f : -1.0f;
    const float in = smoothstep(-25.0f, 5.0f, std::min(at - r.from, r.to - at));
    const float x = at / 85 + 9 * h(3, 5);  // (a gap in the trees, then a stretch of them, some 70 m and 15 m)
    const float f = x - std::floor(x);
    r.open[i] = in * smoothstep(0.0f, 0.12f, f) * (1 - smoothstep(0.80f, 0.92f, f)) * (1 - smoothstep(8.0f, 11.0f, r.rise[i]));
  }
  r.trailSide = side < 0 ? -1.0f : 1.0f;
  // (All of it lower, if that's needed to keep it well under the trail.)
  float least = 1e9f;
  for (float s = r.from; s <= r.to; s += 5) {
    const Vector3 q = road.at(s).pos;
    float across, wy;
    if (r.nearest(q.x, q.z, 1e9f, &across, &wy)) least = std::min(least, q.y - wy);
  }
  const float down = std::max(0.0f, 1.9f - least);
  for (size_t i = 0; i < n; i++) r.path[i].y -= down, r.rise[i] += down;
}

const Stretch* Landform::at(float s) const {
  for (const Stretch& st : stretches)
    if (s >= st.from && s <= st.to) return &st;
  return nullptr;
}

float Landform::weight(Setting kind, float s, const Stretch** out) const {
  const Stretch* st = at(s);
  if (!st || st->kind != kind) return 0;
  if (out) *out = st;
  return smoothstep(st->from, st->from + 70, s) * (1 - smoothstep(st->to - 70, st->to, s));
}

const Bridge* Landform::bridgeAt(float s, float pad) const {
  for (const Bridge& b : bridges)
    if (s >= b.from - pad && s <= b.to + pad) return &b;
  return nullptr;
}

float Landform::mountains(float dx, float dz) const {
  if (open <= 0) return 1;
  float c = std::cos(std::atan2(dz, dx) - openDir);
  return 1 - open * smoothstep(-0.25f, 0.55f, c);
}

Landform planLandform(const Course& c, const Road& road, float cell) {
  Landform f;
  std::mt19937 rng(c.seed * 2246822519u + 77u);
  auto u = [&] { return float(rng() & 0xFFFFFF) / float(0x1000000); };  // the same on every build
  const bool trail = c.bike == Bike::Mtb;
  const float hw = road.width / 2;

  // The stage as a whole.
  if (u() < 0.55f) f.open = 0.65f + 0.35f * u();
  f.openDir = u() * 6.2831853f;
  f.relief = 0.75f + 0.6f * u();
  // A named route's stage says what it wants; the seed fills in the rest.
  const Curation& plan = c.plan;
  if (plan.on && plan.open >= 0) f.open = plan.open, f.openDir = plan.openDir;
  if (plan.on && plan.relief >= 0) f.relief = plan.relief;

  // Where the road is busy with something else: stacks of hairpins (the
  // legs between the bends too), and the last of a climb with its
  // arch and peaks.
  const int n = int(road.pts.size());
  // Metres along the road to the nearest hairpin (all: a trail's extra ones,
  // RoadPoint::played, too. Those were folded into the woods and the open
  // ground after the stretches below were laid out, so they don't count
  // there: the woods stay where they were, with hairpins in them).
  auto gaps = [&](bool all) {
    std::vector<int> gap(size_t(n), 1 << 20);
    auto pin = [&](int i) { return road.pts[size_t(i)].hairpin > 0.02f && (all || !road.pts[size_t(i)].played); };
    for (int i = 0, last = -(1 << 20); i < n; i++) {
      if (pin(i)) last = i;
      gap[size_t(i)] = i - last;
    }
    for (int i = n - 1, next = 1 << 21; i >= 0; i--) {
      if (pin(i)) next = i;
      gap[size_t(i)] = std::min(gap[size_t(i)], next - i);
    }
    return gap;
  };
  const std::vector<int> pinGap = gaps(true), climbGap = gaps(false);
  auto climbNear = [&](float s) { return climbGap[size_t(std::clamp(int(s + road.lead), 0, n - 1))]; };
  auto pinNear = [&](float s) { return pinGap[size_t(std::clamp(int(s + road.lead), 0, n - 1))]; };
  const bool climb = c.isClimb();
  const float top = c.summitAt();
  auto summit = [&](float s, float before, float after) { return climb && s > top - before && s < top + after; };
  auto meanGrade = [&](float a, float b) { return (c.heightAt(b) - c.heightAt(a)) / std::max(1.0f, b - a) * 100; };

  // Stretches, with open road between.
  Setting last = Setting::Open;
  int villages = 0;
  for (const Stretch& st : plan.stretches) {
    Stretch q = st;
    q.from = std::max(0.0f, q.from), q.to = std::min(c.length, q.to);
    if (q.kind != Setting::Open && q.to - q.from >= 60 && (f.stretches.empty() || q.from >= f.stretches.back().to)) f.stretches.push_back(q);
  }
  for (float s = 60 + 220 * u(); s < c.length - 280 && !plan.on;) {
    float len = 260 + 340 * u();
    len = std::min(len, c.length - 60 - s);
    bool busy = false;
    for (float a = s - 40; a <= s + len + 40 && !busy; a += 10) busy = climbNear(a) < (trail ? 140 : 360) || summit(a, 500, 220);
    if (busy) {
      s += 60;
      continue;
    }
    float w[kSettings], sum = 0;
    for (int k = 0; k < kSettings; k++) {
      w[k] = Setting(k) == last ? 0.0f : settingWeight(c.biome, Setting(k));
      // A village wants a street that isn't a wall, and one or two is plenty.
      if (Setting(k) == Setting::Village && (std::fabs(meanGrade(s, s + len)) > 5 || villages >= (c.length > 3000 ? 2 : 1))) w[k] = 0;
      sum += w[k];
    }
    if (sum <= 0) {
      s += 200;
      continue;
    }
    float pick = u() * sum;
    int kind = 0;
    for (int k = 0; k < kSettings; k++) {
      if (w[k] <= 0) continue;
      kind = k;
      if ((pick -= w[k]) < 0) break;
    }
    Stretch st;
    st.kind = Setting(kind);
    if (st.kind == Setting::Village) len = std::min(len, 230 + 90 * u()), villages++;
    st.from = s, st.to = s + len;
    st.side = u() < 0.5f ? 1 : -1;
    st.size = 0.75f + 0.5f * u();
    f.stretches.push_back(st);
    last = st.kind;
    s += len + 120 + 300 * u();
  }

  // Whether a stream can cross at s; and the bridge there, if its gully
  // fits (a depth of 0: the usual, from the seed).
  auto spot = [&](float s) {
    if (pinNear(s) < 130 || summit(s, 540, 160) || std::fabs(c.gradeAt(s)) > 7) return false;
    const Stretch* st = nullptr;
    for (float a : {s - 45, s, s + 45})
      if (const Stretch* q = f.at(a))
        if (q->kind == Setting::Village || q->kind == Setting::Gorge || q->kind == Setting::Ridge) st = q;
    return !st;
  };
  auto bridge = [&](float s, float depth, float bend = 0.6f) {
    RoadPoint rp = road.at(s);
    // (A winding trail only has to line up for its short footbridge.)
    const float line = trail && !c.real() ? 22.0f : 45.0f;
    if (Vector3DotProduct(road.at(s - line).forward, road.at(s + line).forward) < 0.82f) return false;
    Bridge b;
    b.at = s;
    b.centre = rp.pos;
    // Down a balcony's hillside; anywhere else, either way.
    const Stretch* here = f.at(s);
    float sign = here && here->kind == Setting::Balcony ? -float(here->side) : (u() < 0.5f ? 1.0f : -1.0f);
    float skew = (u() - 0.5f) * 0.6f;
    Vector3 d = Vector3Scale(rp.right, sign);
    b.dir = Vector3Normalize({d.x * std::cos(skew) - d.z * std::sin(skew), 0, d.x * std::sin(skew) + d.z * std::cos(skew)});
    b.depth = trail ? 4 + 3 * u() : 6.5f + 5.5f * u();
    if (depth > 0) b.depth = depth;
    b.bed = std::max(trail ? 2.5f : 3.5f, 1.3f * cell);
    b.half = b.bed + std::max(1.3f * b.depth, 2.0f * cell);
    b.up = 150 + 130 * u(), b.down = 150 + 130 * u();
    // The road anywhere else near the stream's line cuts the gully short there.
    bool ok = true;
    for (int i = 0; i < n && ok; i += 3) {
      float at = float(i) - road.lead;
      if (std::fabs(at - s) < b.half + 25) continue;
      float along, across;
      b.locate(road.pts[size_t(i)].pos.x, road.pts[size_t(i)].pos.z, &along, &across);
      if (std::fabs(across) > b.half + hw + 16) continue;
      if (along >= 0) b.down = std::min(b.down, along - 30);
      else b.up = std::min(b.up, -along - 30);
      ok = b.up >= 80 && b.down >= 80;
    }
    if (!ok) return false;
    // The deck: as far each way as the road is over the gully.
    auto over = [&](float a) {
      float along, across;
      Vector3 p = road.at(a).pos;
      b.locate(p.x, p.z, &along, &across);
      return std::fabs(across) < b.half;
    };
    b.from = s, b.to = s;
    while (over(b.from) && s - b.from < 40) b.from -= 1;
    while (over(b.to) && b.to - s < 40) b.to += 1;
    if (b.to - b.from > 64) return false;  // the road runs along the gully rather than across it
    b.from -= 1.5f, b.to += 1.5f;
    // A bridge is built straight: the road over it, and a little way onto
    // each bank, mustn't visibly bend (by default no more than 0.6 m off a
    // straight line).
    {
      Vector3 a = road.at(b.from - 4).pos, z = road.at(b.to + 4).pos;
      Vector3 chord = Vector3Normalize({z.x - a.x, 0, z.z - a.z});
      Vector3 sideways{-chord.z, 0, chord.x};
      for (float q = b.from - 4; q <= b.to + 4; q += 2) {
        Vector3 p = road.at(q).pos;
        if (std::fabs((p.x - a.x) * sideways.x + (p.z - a.z) * sideways.z) > bend) return false;
      }
    }
    f.bridges.push_back(b);
    return true;
  };
  // An invented place's trail over its river (place.h): the land has its
  // channel already.
  if (c.place)
    for (const RealPlace::Span& sp : c.place->spans) {
      const float from = sp.from - c.placeFrom, to = sp.to - c.placeFrom;
      if (from < -road.lead + 2 || to > c.length + road.tail - 2) continue;
      Bridge b;
      b.dug = false, b.planned = true;
      b.from = from, b.to = to, b.at = (from + to) / 2;
      const RoadPoint rp = road.at(b.at);
      b.centre = rp.pos, b.dir = rp.right;
      const Vector2 mid = c.place->trailAt(sp.from + (to - from) / 2);
      b.depth = std::max(1.5f, c.place->trailHeight((sp.from + sp.to) / 2) - c.place->height(mid.x, mid.y));
      b.bed = (to - from) / 2 - 2, b.half = (to - from) / 2 + 2;
      b.up = b.down = 60;
      f.bridges.push_back(b);
    }
  // A route's own streams: each at the nearest place to where it was asked
  // for that will take one.
  // (Straight if it can be anywhere near; failing that, as nearly so as the
  // route allows: a route's own stream is part of its story.)
  for (const PlannedBridge& pb : plan.bridges) {
    bool done = false;
    for (float bend : {0.6f, 1.2f, 2.5f})
      for (float off = 0; off <= 240 && !done; off += 5)
        for (float sign : {1.0f, -1.0f}) {
          float s = pb.at + sign * off;
          if (done || s < 60 || s > c.length - 60 || (off == 0 && sign < 0)) continue;
          bool near = false;
          for (const Bridge& b : f.bridges) near = near || std::fabs(b.at - s) < 150;
          if (!near && spot(s) && bridge(s, pb.depth, bend)) done = true, f.bridges.back().planned = true;
        }
  }
  // Streams. Each wants a straightish, not too steep bit of road, clear of
  // hairpins, the summit, villages, gorges and ridges, and a line the road
  // doesn't wander back across.
  // (Not in the dunes: the rain sinks into the sand, no stream runs.)
  for (float s = 180 + 500 * u(); s < c.length - 150 && !plan.on && c.biome != BiomeId::Dunes; s += 40) {
    if (!spot(s) || !bridge(s, 0)) continue;
    s += 900 + 1300 * u();
  }

  // Rivers: alongside a gentle stretch of road clear of villages, gorges,
  // ridges, hairpins, the summit and the bridges' streams, on the downhill
  // side of a balcony. Not in the dunes or the city, nor frozen. (In the
  // canyon too: a river in the bottom, green along its banks, like the Virgin.)
  // (Nor along a cliff path: the sea is beside it, and the streams come
  // down their combes across it to the sea.)
  const bool wet = c.biome != BiomeId::Dunes && c.biome != BiomeId::Neon && c.biome != BiomeId::Winter &&
                   c.biome != BiomeId::CoastPath;
  // (On about half the stages.)
  const bool rivers = wet && !plan.on && u() < 0.5f;
  for (float s = 120 + 300 * u(); rivers && s < c.length - 450; s += 50) {
    const float len = 280 + 320 * u();
    if (s + len > c.length - 120) break;
    bool ok = std::fabs(meanGrade(s, s + len)) < 4.5f;
    int side = u() < 0.5f ? 1 : -1;
    for (float a = s - 60; a <= s + len + 60 && ok; a += 10) {
      ok = pinNear(a) > 120 && !summit(a, 300, 150) && !f.bridgeAt(a, 160);
      if (const Stretch* q = f.at(a)) {
        ok = ok && q->kind != Setting::Village && q->kind != Setting::Gorge && q->kind != Setting::Ridge;
        if (q->kind == Setting::Balcony) side = -q->side;
      }
    }
    if (!ok) continue;
    River r;
    r.from = s, r.to = s + len, r.side = side;
    r.half = (trail ? 3.0f : 4.0f) + 3.0f * u();
    r.bank = 7 + 4 * u();
    const float off = hw + 3 + r.bank + r.half + 4 * u();  // its middle from the road's
    const float drop = 2.2f + 1.6f * u();                   // its surface below the road
    const float swing = 110;                                // the bends away at each end
    for (float a = s - swing; a <= s + len + swing; a += 4) {
      RoadPoint rp = road.at(std::clamp(a, 0.0f, c.length));
      float out = a < s ? (s - a) / swing : a > s + len ? (a - s - len) / swing : 0.0f;
      float o = off + 160 * out * out + 2.5f * (1 + std::sin(a * 0.021f));  // (and a little meander, outwards)
      Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, float(side) * o));
      p.y = c.heightAt(std::clamp(std::min(std::max(a, s), s + len), 0.0f, c.length)) - drop - 3 * out;
      r.path.push_back(p);
    }
    // Clear of the rest of the road all the way.
    for (const Vector3& p : r.path)
      for (int i = 0; i < n && ok; i += 4) {
        float at = float(i) - road.lead;
        const Vector3& q = road.pts[size_t(i)].pos;
        float d = std::hypot(p.x - q.x, p.z - q.z);
        // (Its own stretch keeps the planned gap; elsewhere a little more.)
        float need = at > s - swing - 20 && at < s + len + swing + 20 ? off - 1.5f : hw + r.half + r.bank + 6;
        ok = d >= std::min(need, off - 1.5f) || (d >= hw + r.half + r.bank + 6);
      }
    if (!ok) continue;
    // Downhill: the end it runs to is the lower; the surface never rises on the way.
    if (r.path.front().y < r.path.back().y) std::reverse(r.path.begin(), r.path.end());
    for (size_t i = 1; i < r.path.size(); i++) r.path[i].y = std::min(r.path[i].y, r.path[i - 1].y);
    if (gRivers) shapeRiver(r, road, uint32_t(c.seed) + uint32_t(f.rivers.size()) * 131u);
    f.rivers.push_back(r);
    s += len + 700 + 900 * u();
  }
  return f;
}

void straightenBridges(Road& road, const Landform& f) {
  const int n = int(road.pts.size());
  if (n < 3) return;
  for (const Bridge& b : f.bridges) {
    const float a = b.from - kBridgeBank, z = b.to + kBridgeBank;
    if (a - kBridgeEase < road.first() + 1 || z + kBridgeEase > road.last() - 1) continue;
    const Vector3 pa = road.at(a).pos, pz = road.at(z).pos;
    const float len = z - a;
    std::vector<Vector3> moved;
    const int i0 = int(std::floor(a - kBridgeEase + road.lead)), i1 = int(std::ceil(z + kBridgeEase + road.lead));
    for (int i = i0; i <= i1; i++) {
      RoadPoint& rp = road.pts[size_t(i)];
      const float q = float(i) - road.lead, t = (q - a) / len;
      // The line through the deck's ends, carried on past them.
      Vector3 line{pa.x + (pz.x - pa.x) * t, 0, pa.z + (pz.z - pa.z) * t};
      float w = q < a ? smoothstep(a - kBridgeEase, a, q) : q > z ? 1 - smoothstep(z, z + kBridgeEase, q) : 1.0f;
      rp.pos.x += (line.x - rp.pos.x) * w;
      rp.pos.z += (line.z - rp.pos.z) * w;
    }
    // Headings from the new line (one point further each way, so the ends match their neighbours).
    for (int i = std::max(1, i0 - 1); i <= std::min(n - 2, i1 + 1); i++) {
      RoadPoint& rp = road.pts[size_t(i)];
      const Vector3 &p = road.pts[size_t(i - 1)].pos, &q = road.pts[size_t(i + 1)].pos;
      Vector3 fw = Vector3Normalize({q.x - p.x, 0, q.z - p.z});
      Vector3 right{-fw.z, 0, fw.x};
      if (Vector3DotProduct(right, rp.right) < 0) right = Vector3Scale(right, -1);
      rp.forward = fw, rp.right = right;
    }
  }
}

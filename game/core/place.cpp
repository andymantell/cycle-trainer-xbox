#include "place.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "paths.h"

using nlohmann::json;

bool HeightGrid::covers(float x, float z, float margin) const {
  return x >= x0 + margin && z >= z0 + margin && x <= x0 + float(nx - 1) * cell - margin && z <= z0 + float(nz - 1) * cell - margin;
}

float HeightGrid::at(float x, float z) const {
  if (h.empty()) return 0;
  float fx = std::clamp((x - x0) / cell, 0.0f, float(nx - 1) - 0.001f);
  float fz = std::clamp((z - z0) / cell, 0.0f, float(nz - 1) - 0.001f);
  int ix = int(fx), iz = int(fz);
  float tx = fx - float(ix), tz = fz - float(iz);
  auto v = [&](int a, int b) { return h[size_t(b) * size_t(nx) + size_t(a)]; };
  float a = v(ix, iz) + (v(ix + 1, iz) - v(ix, iz)) * tx;
  float b = v(ix, iz + 1) + (v(ix + 1, iz + 1) - v(ix, iz + 1)) * tx;
  return a + (b - a) * tz;
}

float PlaceLand::height(float x, float z) const {
  if (!nearLand.covers(x, z)) return farLand.at(x, z);
  // (How far inside the near grid: its last 100 m blend into the far one,
  // so there's no step where one ends.)
  float in = std::min({x - nearLand.x0, z - nearLand.z0, nearLand.x0 + float(nearLand.nx - 1) * nearLand.cell - x,
                       nearLand.z0 + float(nearLand.nz - 1) * nearLand.cell - z});
  float t = std::clamp(in / 100.0f, 0.0f, 1.0f);
  float n = nearLand.at(x, z);
  return t >= 1 ? n : farLand.at(x, z) + (n - farLand.at(x, z)) * t * t * (3 - 2 * t);
}

Vector2 RealPlace::trailAt(float s) const {
  if (trail.size() < 2) return {0, 0};
  const float last = length();
  if (s < 0 || s > last) {
    // Straight on, the way the trail's ends point (over their last 10 m).
    bool before = s < 0;
    Vector2 end = before ? trail.front() : trail.back();
    Vector2 in = before ? trail[std::min<size_t>(10, trail.size() - 1)] : trail[trail.size() - 1 - std::min<size_t>(10, trail.size() - 1)];
    Vector2 d = {end.x - in.x, end.y - in.y};
    float l = std::max(1e-3f, std::hypot(d.x, d.y));
    float over = before ? -s : s - last;
    return {end.x + d.x / l * over, end.y + d.y / l * over};
  }
  size_t i = std::min(size_t(s), trail.size() - 2);
  float f = s - float(i);
  return {trail[i].x + (trail[i + 1].x - trail[i].x) * f, trail[i].y + (trail[i + 1].y - trail[i].y) * f};
}

float RealPlace::trailHeight(float s) const {
  if (trailY.empty()) return 0;
  if (s <= 0 || s >= length()) {
    // Off the ends: the land itself, eased in from the trail's last height.
    Vector2 p = trailAt(s);
    float end = s <= 0 ? trailY.front() : trailY.back();
    float over = s <= 0 ? -s : s - length();
    float t = std::min(1.0f, over / 40.0f);
    return end + (height(p.x, p.y) - end) * t;
  }
  size_t i = std::min(size_t(s), trailY.size() - 2);
  float f = s - float(i);
  return trailY[i] + (trailY[i + 1] - trailY[i]) * f;
}

namespace {

HeightGrid readGrid(const json& g, const std::string& path, float base, float scale) {
  HeightGrid out;
  out.x0 = g.at("x").get<float>(), out.z0 = g.at("z").get<float>(), out.cell = g.at("cell").get<float>();
  out.nx = g.at("nx").get<int>(), out.nz = g.at("nz").get<int>();
  if (out.nx < 2 || out.nz < 2) throw std::runtime_error(path + ": too small");
  const size_t n = size_t(out.nx) * size_t(out.nz);
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::vector<uint8_t> raw(n * 2);
  in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
  if (size_t(in.gcount()) != raw.size()) throw std::runtime_error(path + ": short");
  out.h.resize(n);
  for (size_t i = 0; i < n; i++) out.h[i] = base + float(uint16_t(raw[2 * i] | (raw[2 * i + 1] << 8))) / scale;
  return out;
}

std::vector<Vector2> points(const json& a) {
  std::vector<Vector2> out;
  out.reserve(a.size());
  for (auto& p : a) out.push_back({p.at(0).get<float>(), p.at(1).get<float>()});
  return out;
}

// An area of the map filled into a grid (even-odd, by rows): each sample
// inside it takes its value, if higher than what it has.
void fill(HeightGrid& g, const std::vector<Vector2>& ring, float value) {
  if (ring.size() < 3) return;
  std::vector<float> xs;
  for (int r = 0; r < g.nz; r++) {
    const float z = g.z0 + float(r) * g.cell;
    xs.clear();
    for (size_t i = 0, j = ring.size() - 1; i < ring.size(); j = i++) {
      const Vector2 a = ring[i], b = ring[j];
      if ((a.y > z) != (b.y > z)) xs.push_back(a.x + (z - a.y) / (b.y - a.y) * (b.x - a.x));
    }
    std::sort(xs.begin(), xs.end());
    for (size_t k = 0; k + 1 < xs.size(); k += 2) {
      int c0 = std::max(0, int(std::ceil((xs[k] - g.x0) / g.cell))), c1 = std::min(g.nx - 1, int(std::floor((xs[k + 1] - g.x0) / g.cell)));
      for (int c = c0; c <= c1; c++) {
        float& v = g.h[size_t(r) * size_t(g.nx) + size_t(c)];
        v = std::max(v, value);
      }
    }
  }
}

void blur(HeightGrid& g, int rad) {
  std::vector<float> tmp(g.h.size());
  for (int pass = 0; pass < 2; pass++) {
    for (int r = 0; r < g.nz; r++)
      for (int c = 0; c < g.nx; c++) {
        float sum = 0;
        int n = 0;
        for (int k = -rad; k <= rad; k++) {
          int q = pass == 0 ? c + k : r + k;
          if (q < 0 || q >= (pass == 0 ? g.nx : g.nz)) continue;
          sum += pass == 0 ? g.h[size_t(r) * size_t(g.nx) + size_t(q)] : g.h[size_t(q) * size_t(g.nx) + size_t(c)];
          n++;
        }
        tmp[size_t(r) * size_t(g.nx) + size_t(c)] = sum / float(n);
      }
    g.h.swap(tmp);
  }
}

// The place's grids: from its survey and its map.
std::shared_ptr<const PlaceLand> readLand(const json& j, const std::string& dir, const std::vector<RealPlace::Area>& areas) {
  auto p = std::make_shared<PlaceLand>();
  const float base = j.at("base").get<float>(), scale = j.at("scale").get<float>();
  p->nearLand = readGrid(j.at("near"), dir + "/near.r16", base, scale);
  p->farLand = readGrid(j.at("far"), dir + "/far.r16", base, scale);
  if (j.contains("cover")) {
    // An invented place says what grows at every sample.
    const std::vector<std::string> kinds = j["cover"].get<std::vector<std::string>>();
    const HeightGrid raw = readGrid(j.at("near"), dir + "/cover.r16", 0, 1);
    p->cover = p->spruce = p->wet = p->lake = raw;
    const float lakeY = j.value("lake", -1e9f);
    for (size_t i = 0; i < raw.h.size(); i++) {
      const std::string& k = kinds.at(size_t(raw.h[i]));
      const bool spruce = k == "spruce wood";
      p->cover.h[i] = spruce || k == "birch wood" ? 1.0f : 0.0f;
      p->spruce.h[i] = spruce ? 1.0f : 0.0f;
      p->wet.h[i] = k == "bog" || k == "lake" || k == "river" || k == "sea" ? 1.0f : 0.0f;
      p->lake.h[i] = k == "lake" && lakeY > -1e8f ? 1.0f : 0.0f;
    }
    blur(p->cover, 1), blur(p->spruce, 4), blur(p->wet, 1), blur(p->lake, 1);
    // The land by a lake comes down to its water and goes on under it, so
    // the shore is a smooth line rather than the samples' steps.
    for (size_t i = 0; i < raw.h.size(); i++) {
      const float in = p->lake.h[i];
      float& y = p->nearLand.h[i];
      if (in > 0.5f) y = std::min(y, lakeY - 1.4f * (in - 0.5f) - 0.05f);
      else if (in > 0 && kinds.at(size_t(raw.h[i])) != "river") y = std::max(std::min(y, lakeY + 0.3f + 4 * (0.5f - in)), lakeY + 1.2f * (0.5f - in));
    }
    return p;
  }
  // The woods, from the map.
  HeightGrid& cv = p->cover;
  cv.cell = 4;
  cv.x0 = p->nearLand.x0, cv.z0 = p->nearLand.z0;
  cv.nx = int(float(p->nearLand.nx - 1) * p->nearLand.cell / cv.cell) + 1;
  cv.nz = int(float(p->nearLand.nz - 1) * p->nearLand.cell / cv.cell) + 1;
  cv.h.assign(size_t(cv.nx) * size_t(cv.nz), 0.0f);
  for (const RealPlace::Area& a : areas) {
    if (a.kind == "wood") fill(cv, a.ring, 1.0f);
    else if (a.kind == "scrub") fill(cv, a.ring, 0.4f);
  }
  blur(cv, 1);
  p->heath = cv;
  std::fill(p->heath.h.begin(), p->heath.h.end(), 0.0f);
  for (const RealPlace::Area& a : areas)
    if (a.kind == "heath") fill(p->heath, a.ring, 1.0f);
  blur(p->heath, 2);
  return p;
}

// The same for every trail of a place: read once, and shared while any of them is held.
std::shared_ptr<const PlaceLand> landOf(const json& j, const std::string& dir, const std::vector<RealPlace::Area>& areas) {
  static std::mutex m;
  static std::map<std::string, std::weak_ptr<const PlaceLand>> held;
  std::lock_guard<std::mutex> lock(m);  // (held while it's read: the trails load side by side, and all want it)
  std::weak_ptr<const PlaceLand>& w = held[dir];
  std::shared_ptr<const PlaceLand> land = w.lock();
  if (!land) w = land = readLand(j, dir, areas);
  return land;
}

}  // namespace

std::shared_ptr<const RealPlace> loadPlaceFrom(const std::string& dir, const std::string& trail) {
  std::ifstream in(dir + "/place.json");
  if (!in) throw std::runtime_error("place " + dir + ": no place.json");
  json j;
  in >> j;
  auto p = std::make_shared<RealPlace>();
  p->id = j.value("id", "");
  p->name = j.value("name", p->id);
  p->credit = j.value("credit", "");
  p->creditLine = j.value("credit_line", p->credit);
  if (j.contains("features"))
    for (auto& [kind, list] : j["features"].items())
      for (auto& f : list)
        if (f.contains("ring")) p->areas.push_back({kind, points(f["ring"])});
  p->land = landOf(j, dir, p->areas);
  if (j.contains("cover")) p->lakeY = j.value("lake", p->lakeY);
  p->dataCell = j.value("data_cell", 50.0f);

  // The trail, every metre.
  p->invented = j.value("invented", false);
  if (j.contains("sea")) p->sea = j["sea"].get<float>();
  if (!trail.empty() && !(j.contains("trails") && j["trails"].contains(trail))) throw std::runtime_error("place " + dir + ": no trail " + trail);
  const json& t = j.contains("trails") ? (trail.empty() ? j["trails"].front() : j["trails"][trail]) : j.at("trail");
  for (auto& b : t.value("bridges", json::array())) p->spans.push_back({b.at(0).get<float>(), b.at(1).get<float>()});
  const float step = t.value("step", 2.0f);
  std::vector<Vector2> pts = points(t.at("xz"));
  if (pts.size() < 2) throw std::runtime_error("place " + dir + ": no trail");
  const int n = int(float(pts.size() - 1) * step);
  p->trail.resize(size_t(n) + 1);
  for (int s = 0; s <= n; s++) {
    float f = float(s) / step;
    size_t i = std::min(size_t(f), pts.size() - 2);
    float u = f - float(i);
    p->trail[size_t(s)] = {pts[i].x + (pts[i + 1].x - pts[i].x) * u, pts[i].y + (pts[i + 1].y - pts[i].y) * u};
  }
  // Its heights, smoothed over a few metres where the survey is fine (the
  // lidar's ruts and roots are the trail's surface, not its line), further
  // where it's coarse (50 m posts, between which the land is a guess).
  std::vector<float> raw(p->trail.size());
  for (size_t i = 0; i < raw.size(); i++) raw[i] = p->land->nearLand.at(p->trail[i].x, p->trail[i].y);
  const int half = std::clamp(int(p->dataCell * 3), 6, 40);
  std::vector<double> sum(raw.size() + 1, 0);
  for (size_t i = 0; i < raw.size(); i++) sum[i + 1] = sum[i] + raw[i];
  p->trailY.resize(raw.size());
  for (int i = 0; i <= n; i++) {
    int a = std::max(0, i - half), b = std::min(n, i + half);
    p->trailY[size_t(i)] = float((sum[size_t(b) + 1] - sum[size_t(a)]) / double(b - a + 1));
  }

  if (t.contains("y")) {
    // (An invented place's trail is built to a profile of its own.)
    const std::vector<float> ys = t["y"].get<std::vector<float>>();
    if (ys.size() != pts.size()) throw std::runtime_error("place " + dir + ": the trail's heights don't match its line");
    for (int s = 0; s <= n; s++) {
      const float f = float(s) / step;
      const size_t i = std::min(size_t(f), ys.size() - 2);
      p->trailY[size_t(s)] = ys[i] + (ys[i + 1] - ys[i]) * (f - float(i));
    }
  }

  if (!p->invented)
    for (const RealPlace::Span& b : p->spans) {
      // A bridge's deck is level, a stride above the higher bank (the lidar
      // has only the river's bed there), and the trail climbs to it over
      // its last few metres each side.
      constexpr float kRise = 0.8f, kRamp = 13;
      const float y = std::max(p->trailHeight(b.from - 2), p->trailHeight(b.to + 2)) + kRise;
      for (int s = std::max(0, int(b.from - kRamp)); s <= std::min(n, int(b.to + kRamp)); s++) {
        const float off = std::max({0.0f, b.from - float(s), float(s) - b.to}) / kRamp;
        const float w = 1 - off * off * (3 - 2 * off);
        p->trailY[size_t(s)] += (y - p->trailY[size_t(s)]) * w;
      }
    }

  p->start = t.value("start", 0.0f), p->end = t.value("end", p->length());
  if (j.contains("trails"))
    for (auto& [id, o] : j["trails"].items()) {
      if (&o == &t) continue;
      const std::vector<Vector2> line = points(o.at("xz"));
      const float at = o.value("step", 2.0f);
      const size_t a = size_t(o.value("start", 0.0f) / at), b = std::min(line.size(), size_t(o.value("end", 0.0f) / at) + 1);
      p->others.emplace_back(line.begin() + long(a), line.begin() + long(b));
    }

  for (auto& q : j.value("buildings", json::array()))
    p->buildings.push_back({{q.at("x").get<float>(), q.at("z").get<float>()}, q.at("w").get<float>(), q.at("d").get<float>(), q.value("yaw", 0.0f), q.value("style", "cottage")});
  for (auto& q : j.value("things", json::array()))
    p->things.push_back({q.at("model").get<std::string>(), {q.at("x").get<float>(), q.at("z").get<float>()}, q.value("yaw", 0.0f), q.value("scale", 1.0f)});
  for (auto& q : j.value("passes", json::array()))
    p->passes.push_back({q.value("at", 0.0f), q.value("off", 0.0f), q.value("name", ""), q.value("kind", "")});
  if (j.contains("features")) {
    for (auto& [kind, list] : j["features"].items()) {
      for (auto& f : list) {
        if (f.contains("ring")) continue;  // (an area: read above)
        if (f.contains("line")) p->lines.push_back({kind, points(f["line"]), f.value("half", 0.0f), f.value("surface", "")});
        else if (kind == "tor") p->tors.push_back({{f.value("x", 0.0f), f.value("z", 0.0f)}, f.value("name", ""), f.value("kind", "")});
      }
    }
  }
  // (The paths that part from the trail or cross it, drawn as an invented place's other trails are.)
  if (!p->invented)
    for (const RealPlace::Line& l : p->lines)
      if (l.kind == "path" && l.surface != "wood") {
        std::vector<Vector2> fine;
        for (size_t i = 0; i + 1 < l.pts.size(); i++) {
          const Vector2 a = l.pts[i], b = l.pts[i + 1];
          const int k = std::max(1, int(std::lround(std::hypot(b.x - a.x, b.y - a.y) / 2)));
          for (int q = 0; q < k; q++) fine.push_back({a.x + (b.x - a.x) * float(q) / float(k), a.y + (b.y - a.y) * float(q) / float(k)});
        }
        fine.push_back(l.pts.back());
        p->others.push_back(fine);
      }
  return p;
}

std::shared_ptr<const RealPlace> loadPlace(const std::string& id, const std::string& trail) {
  static std::mutex m;
  static std::map<std::string, std::shared_ptr<const RealPlace>> cache;
  const std::string key = id + "/" + trail;
  {
    std::lock_guard<std::mutex> lock(m);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
  }
  // (Not held while it loads: a route's trails load side by side.)
  std::shared_ptr<const RealPlace> p = loadPlaceFrom(dataRoot() + "/places/" + id, trail);
  std::lock_guard<std::mutex> lock(m);
  return cache.emplace(key, std::move(p)).first->second;  // (the first in, if two asked at once)
}

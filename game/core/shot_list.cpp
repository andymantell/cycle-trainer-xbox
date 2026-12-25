#include "shot_list.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <utility>

#include "game.h"

namespace {

std::vector<std::string> words(const std::string& line) {
  std::vector<std::string> t;
  std::istringstream in(line);
  for (std::string w; in >> w;) t.push_back(w);
  return t;
}

// Options with no value after them.
bool bare(const std::string& k) { return k == "--perf" || k == "--no-hud" || k == "--warp" || k == "--no-probe"; }
// Where the camera is: a new picture on the same stage.
bool camera(const std::string& k) { return k == "--view" || k == "--s" || k == "--zoom" || k == "--orbit" || k == "--look" || k == "--rider-mud"; }
// The renderer's switches: set for each picture, the stage as it is.
bool renderer(const std::string& k) {
  if (k == "--leaves" || k == "--leaf-edges" || k == "--leaf-flutter" || k == "--leaf-reach") return true;
  return k == "--prepass" || k == "--async" || k == "--ground" || k == "--gi" || k == "--reflect" || k == "--motion-blur" || k == "--upscale" || k == "--res" || k == "--fps" || k == "--clouds" || k == "--fog" || k == "--rider-look" || k == "--gpu-marks" ||
         k == "--contact" || k == "--tone" || k == "--farcover" || k == "--lod-fade" || k == "--shadow-fade" || k == "--shadow-steady" || k == "--soft-shadows" || k == "--cloud-beams" || k == "--rough-light" || k == "--bed-light" || k == "--snow-sparkle" || k == "--moss-shells" || k == "--gpu-cull" || k == "--patch-error" || k == "--mesh-error" || k == "--boles" || k == "--short-shaders" || k == "--floor" || k == "--water-chop" || k == "--water" || k == "--wind" || k == "--sky-field" || k == "--crags" || k == "--grass-cull" || k == "--grass-fine" || k == "--grass-first" || k == "--ground-reads" || k == "--ruts";  // (lighting.h: the host sets them per picture)
}
// Nothing to do with what's drawn.
bool neither(const std::string& k) {
  return k == "--frames" || k == "--clip" || k == "--format" || k == "--no-hud" || k == "--hud" || k == "--perf" || k == "--warp" || k == "--no-probe" ||
         k == "--w" || k == "--h";
}

bool goodName(const std::string& n) {
  if (n.empty()) return false;
  for (char c : n)
    if (!(std::islower((unsigned char)c) || std::isdigit((unsigned char)c) || c == '-')) return false;
  return true;
}

}  // namespace

bool parseShotList(const std::string& text, std::vector<ShotLine>* out, std::string* err) {
  out->clear();
  std::istringstream in(text);
  std::set<std::string> names;
  int number = 0;
  for (std::string line; std::getline(in, line);) {
    number++;
    std::vector<std::string> t = words(line);
    if (t.empty() || t[0][0] == '#') continue;
    ShotLine s;
    s.name = t[0];
    if (!goodName(s.name) || !names.insert(s.name).second) {
      if (err)
        *err = "line " + std::to_string(number) + ": " +
               (goodName(s.name) ? "'" + s.name + "' comes twice" : "bad name '" + s.name + "' (lower-case letters, digits, dashes)");
      return false;
    }
    std::string rest;
    std::vector<std::pair<std::string, std::string>> stage, cam;
    for (size_t i = 1; i < t.size(); i++) {
      rest += t[i] + " ";
      std::string k = t[i], v;
      if (!bare(k) && i + 1 < t.size()) v = t[++i], rest += v + " ";
      if (neither(k)) continue;
      (camera(k) || renderer(k) ? cam : stage).push_back({k, v});
    }
    s.args = parseLaunchArgs(rest);
    // (The scenery alone unless asked: the ride's HUD and its toasts,
    // "Zwift Hub connected" and the like, over pictures meant for the land.)
    s.args.hud = rest.find("--hud on") != std::string::npos;
    // (Sorted, so the same options in another order are the same stage.)
    std::sort(stage.begin(), stage.end());
    std::sort(cam.begin(), cam.end());
    for (auto& [k, v] : stage) s.stageKey += k + " " + v + " ";
    s.cameraKey = s.stageKey + "|";
    for (auto& [k, v] : cam) s.cameraKey += k + " " + v + " ";
    out->push_back(std::move(s));
  }
  return true;
}

int clearShotFiles(const std::string& dir) {
  std::error_code ec;
  // (Listed first, then removed: removing while listing stopped after the
  // first on the Xbox, and the next run pulled the last one's pictures.)
  std::vector<std::filesystem::path> old;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const std::string x = it->path().extension().string();
    if (x == ".jpg" || x == ".png" || x == ".tar" || x == ".part" || x == ".txt") old.push_back(it->path());
  }
  int gone = 0;
  for (const auto& p : old) gone += std::filesystem::remove(p, ec) ? 1 : 0;
  return gone;
}

bool packClip(const std::string& dir, const std::string& name, const std::string& ext, int frames, std::string* err) {
  auto frameName = [&](int i) {
    char n[16];
    std::snprintf(n, sizeof n, "-c%03d.", i);
    return name + n + ext;
  };
  const std::string tar = dir + "/" + name + ".tar", part = tar + ".part";
  std::FILE* out = std::fopen(part.c_str(), "wb");
  if (!out) {
    if (err) *err = "can't write " + part;
    return false;
  }
  bool ok = true;
  std::vector<char> buf(1 << 20);
  static const char kZero[512] = {};
  for (int i = 0; i < frames && ok; i++) {
    const std::string file = frameName(i);
    std::FILE* in = std::fopen((dir + "/" + file).c_str(), "rb");
    if (!in) {
      if (err) *err = "no " + file;
      ok = false;
      break;
    }
    std::fseek(in, 0, SEEK_END);
    const long size = std::ftell(in);
    std::fseek(in, 0, SEEK_SET);
    // A ustar header: name, mode, owner, size and time in octal, checksum.
    char h[512] = {};
    std::snprintf(h, 100, "%s", file.c_str());
    std::snprintf(h + 100, 8, "%07o", 0644);
    std::snprintf(h + 108, 8, "%07o", 0);
    std::snprintf(h + 116, 8, "%07o", 0);
    std::snprintf(h + 124, 12, "%011lo", static_cast<unsigned long>(size));
    std::snprintf(h + 136, 12, "%011lo", 0ul);
    std::memset(h + 148, ' ', 8);
    h[156] = '0';
    std::memcpy(h + 257, "ustar", 6);
    std::memcpy(h + 263, "00", 2);
    unsigned sum = 0;
    for (unsigned char c : h) sum += c;
    std::snprintf(h + 148, 8, "%06o", sum);
    ok = std::fwrite(h, 1, 512, out) == 512;
    long left = size;
    while (ok && left > 0) {
      const size_t n = std::fread(buf.data(), 1, std::min<size_t>(buf.size(), size_t(left)), in);
      if (n == 0) ok = false;
      ok = ok && std::fwrite(buf.data(), 1, n, out) == n;
      left -= long(n);
    }
    std::fclose(in);
    if (ok && size % 512) ok = std::fwrite(kZero, 1, size_t(512 - size % 512), out) == size_t(512 - size % 512);
    if (!ok && err && err->empty()) *err = "couldn't pack " + file;
  }
  ok = ok && std::fwrite(kZero, 1, 512, out) == 512 && std::fwrite(kZero, 1, 512, out) == 512;
  ok = (std::fclose(out) == 0) && ok;
  std::error_code ec;
  if (!ok) {
    std::filesystem::remove(part, ec);
    return false;
  }
  std::filesystem::remove(tar, ec);
  std::filesystem::rename(part, tar, ec);
  if (ec) {
    if (err) *err = "can't rename " + part;
    return false;
  }
  for (int i = 0; i < frames; i++) std::filesystem::remove(dir + "/" + frameName(i), ec);
  return true;
}

void ShotRunner::start(std::vector<ShotLine> lines, std::string dir, std::string ext, int frames) {
  // The lines of each stage together, in the order the stages first come
  // (and in their own order within one), so each stage is built once:
  // a new/old list (chase-900, chase-900-old, chase-2200, ...) built a
  // stage for every line, 6-10 s each on the Xbox.
  std::vector<std::string> keys;
  for (const ShotLine& l : lines)
    if (std::find(keys.begin(), keys.end(), l.stageKey) == keys.end()) keys.push_back(l.stageKey);
  std::stable_sort(lines.begin(), lines.end(), [&](const ShotLine& a, const ShotLine& b) {
    return std::find(keys.begin(), keys.end(), a.stageKey) < std::find(keys.begin(), keys.end(), b.stageKey);
  });
  lines_ = std::move(lines);
  dir_ = std::move(dir), ext_ = std::move(ext);
  frames_ = std::max(1, frames);
  on_ = true;
  next_ = 0, current_ = last_ = nullptr, built_ = false, left_ = sinceCut_ = 0;
  done_.clear();
  std::error_code ec;
  std::filesystem::create_directories(dir_, ec);
  clearShotFiles(dir_);  // (last run's pictures gone, so what's there after this one is all its own)
  from_ = clk::now();
}

ShotRunner::Frame ShotRunner::step(TrainerGame& game) {
  Frame f;
  auto ms = [](clk::time_point t) { return std::chrono::duration<float, std::milli>(clk::now() - t).count(); };
  while (!current_ && next_ < lines_.size()) {
    const ShotLine& l = lines_[next_++];
    began_ = clk::now();
    Done d;
    d.name = l.name;
    const DemoOptions& o = l.args.demo;
    if (l.args.screen != "ride" || !o.probe.empty() || o.mode == "tour" || o.birdMode) {
      d.note = "not in a shot list (the ride screen, the probe, the tour and bird mode have their own runs)";
      done_.push_back(d);
      continue;
    }
    const bool build = !built_ || !last_ || l.stageKey != last_->stageKey;
    d.cut = build || l.cameraKey != last_->cameraKey || mustCut_;
    mustCut_ = false;
    if (build) {
      built_ = false;
      last_ = nullptr;
      std::string err;
      if (!game.rideDemo(o, &err)) {
        d.note = "stage: " + err;
        done_.push_back(d);
        continue;
      }
      game.world().warmUp(60);  // (as a single shot: a minute into the ride)
      built_ = true;
    } else if (d.cut) {
      game.world().place(o);
    }
    game.world().hold = true;
    last_ = &l;
    d.built = build;
    if (d.cut) sinceCut_ = 0;
    left_ = std::max(1, (l.args.frames > 0 ? l.args.frames : frames_) - sinceCut_);
    d.setupMs = ms(began_);
    d.file = l.name + "." + (l.args.format.empty() ? ext_ : l.args.format);
    done_.push_back(d);
    current_ = &l;
    f.begin = true;
    f.cut = d.cut;
  }
  if (!current_) return f;
  f.line = current_;
  sinceCut_++;
  if (clipAt_ < 0 && --left_ <= 0) {
    if (current_->args.clip > 0) clipAt_ = 0, mustCut_ = true, game.world().keepRide();
    else f.save = dir_ + "/" + done_.back().file;
  }
  if (clipAt_ >= 0) {
    char n[16];
    std::snprintf(n, sizeof n, "-c%03d.", clipAt_);
    f.ride = true;
    f.save = dir_ + "/" + current_->name + n + (current_->args.format.empty() ? ext_ : current_->args.format);
  }
  return f;
}

void ShotRunner::saved(bool ok, const std::string& err) {
  if (!current_) return;
  if (clipAt_ >= 0 && ++clipAt_ < current_->args.clip && ok) return;  // (the clip goes on)
  clipAt_ = -1;
  Done& d = done_.back();
  d.ok = ok;
  if (!ok) d.note = err;
  d.frames = sinceCut_;
  d.totalMs = std::chrono::duration<float, std::milli>(clk::now() - began_).count();
  current_ = nullptr;
  std::ofstream(dir_ + "/report.txt") << report();
}

void ShotRunner::packClips() {
  for (Done& d : done_) {
    const ShotLine* l = nullptr;
    for (const ShotLine& x : lines_)
      if (x.name == d.name) l = &x;
    if (!l || l->args.clip <= 0 || !d.ok) continue;
    std::string err;
    const std::string ext = l->args.format.empty() ? ext_ : l->args.format;
    if (packClip(dir_, l->name, ext, l->args.clip, &err)) d.file = l->name + ".tar";
    else d.note += (d.note.empty() ? "" : "; ") + ("not packed: " + err);
  }
  std::ofstream(dir_ + "/report.txt") << report();
}

std::string ShotRunner::report() const {
  int made = 0;
  for (const Done& d : done_) made += d.ok;
  const float secs = std::chrono::duration<float>(clk::now() - from_).count();
  char b[256];
  std::snprintf(b, sizeof b, "Shot list: %d of %d pictures in %.1f s%s\n", made, int(lines_.size()), secs,
                done() ? " (done)" : "");
  std::string r = b;
  r += "name\tfile\tok\tstage built\tcut\tframes\tsetup ms\ttotal ms\tnote\n";
  for (const Done& d : done_) {
    std::snprintf(b, sizeof b, "%s\t%s\t%s\t%s\t%s\t%d\t%.0f\t%.0f\t", d.name.c_str(), d.file.c_str(), d.ok ? "yes" : "no",
                  d.built ? "yes" : "no", d.cut ? "yes" : "no", d.frames, d.setupMs, d.totalMs);
    r += b + d.note + "\n";
  }
  return r;
}

bool ShotRunner::allMade() const {
  int made = 0;
  for (const Done& d : done_) made += d.ok;
  return made == int(lines_.size());
}

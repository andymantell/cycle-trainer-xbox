#include "results.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <vector>

#include "draw2d.h"
#include "hr_zones.h"
#include "portable.h"

std::string clockText(float seconds) {
  int t = int(seconds);
  char b[32];
  if (t >= 3600) std::snprintf(b, sizeof b, "%d:%02d:%02d", t / 3600, t / 60 % 60, t % 60);
  else std::snprintf(b, sizeof b, "%d:%02d", t / 60, t % 60);
  return b;
}

void drawSticker(const Sticker& s, Vector2 c, float r, bool got, const Hud& hud) {
  static const Color kinds[] = {{31, 143, 214, 255}, {46, 160, 90, 255}, {226, 120, 40, 255},
                                {136, 84, 200, 255}, {214, 64, 70, 255},  {40, 150, 160, 255}};
  const Color col = kinds[int(s.kind)], grey{170, 176, 186, 255};
  if (got) {
    DrawCircleV(c, r, col);
    DrawCircleLinesV(c, r * 0.82f, {255, 255, 255, 200});
  } else {
    DrawCircleV(c, r, {255, 255, 255, 120});
    DrawRing(c, r * 0.9f, r, 0, 360, 48, grey);
  }
  const Color ink = got ? WHITE : grey;
  switch (s.kind) {
    case StickerKind::Climbing:  // a mountain with a snowy top
      DrawTriangle({c.x, c.y - r * 0.55f}, {c.x - r * 0.6f, c.y + r * 0.4f}, {c.x + r * 0.6f, c.y + r * 0.4f}, ink);
      break;
    case StickerKind::Rested:  // a crescent moon
      DrawCircleV({c.x - r * 0.08f, c.y}, r * 0.5f, ink);
      DrawCircleV({c.x + r * 0.14f, c.y - r * 0.12f}, r * 0.42f, got ? col : Color{255, 255, 255, 255});
      break;
    default: {
      std::string n = std::to_string(int(s.goal));
      float size = r * (n.size() > 2 ? 0.72f : 0.95f);
      hud.text(n, c.x, c.y - size * 0.55f, size, ink, 1);
    }
  }
}

float drawResults(const RideResults& r, const Hud& hud) {
  const float W = float(GetScreenWidth()), k = GetScreenHeight() / 1080.0f;
  const RideSummary& ride = r.ride;
  hud.titleBand();
  hud.textOnScene("Ride done", W / 2, 60 * k, 84 * k, WHITE, 1);
  char when[64] = "";
  std::time_t t = std::time_t(ride.start);
  if (std::tm lt{}; localtime_r(&t, &lt)) std::strftime(when, sizeof when, "%a %d %b, %H:%M", &lt);
  hud.textOnScene(r.rider + "  \xC2\xB7  " + ride.workout + "  \xC2\xB7  " + when, W / 2, 160 * k, 30 * k, {255, 255, 255, 220}, 1);

  // The numbers, as tiles: training load and heart rate too when there are.
  const bool hr = ride.avgHeartRate > 0;
  char b[8][32];
  char sub[48] = "";
  std::snprintf(b[0], 32, "%s", clockText(ride.seconds).c_str());
  std::snprintf(b[1], 32, "%.1f km", ride.distance / 1000);
  std::snprintf(b[2], 32, "%d m", int(std::lround(ride.climbed)));
  std::snprintf(b[3], 32, "%d W", int(std::lround(ride.avgPower)));
  std::snprintf(b[4], 32, "%d W", int(std::lround(ride.normPower)));
  std::snprintf(b[5], 32, "%d W", int(std::lround(ride.maxPower)));
  std::snprintf(b[6], 32, "%d", int(std::lround(r.load)));
  std::snprintf(b[7], 32, "%d bpm", int(std::lround(ride.avgHeartRate)));
  std::vector<const char*> labels{"TIME", "DISTANCE", "CLIMBING", "AVERAGE POWER", "NORMALISED POWER", "MAX POWER"};
  std::vector<int> which{0, 1, 2, 3, 4, 5};
  if (r.load >= 0) labels.push_back("TRAINING LOAD"), which.push_back(6);
  if (hr) {
    std::snprintf(sub, sizeof sub, "%s  \xC2\xB7  MAX %d", r.load >= 0 ? "AVG HR" : "HEART RATE", int(std::lround(ride.maxHeartRate)));
    labels.push_back(sub), which.push_back(7);
  }
  const int nt = int(which.size());
  float tw = (nt == 8 ? 204 : nt == 7 ? 236 : 260) * k, th = 130 * k, gap = (nt == 8 ? 12 : 20) * k,
        x0 = W / 2 - (float(nt) * tw + float(nt - 1) * gap) / 2, y0 = 230 * k;
  for (int i = 0; i < nt; i++) {
    Rectangle box{x0 + float(i) * (tw + gap), y0, tw, th};
    hud.panel(box);
    hud.text(b[which[size_t(i)]], box.x + tw / 2, box.y + 18 * k, (nt == 8 ? 48 : 56) * k, kInk, 1);
    hud.text(labels[size_t(i)], box.x + tw / 2, box.y + 90 * k, 20 * k, kSoft, 1);
  }

  // The road's profile, distance along and height up, coloured by grade.
  // Personal bests and the ghost go in a line or two in gold under it.
  std::vector<std::string> bestLines;
  const float bestSize = 28 * k;
  for (auto& b : r.bests) {
    if (bestLines.empty()) {
      bestLines.push_back(b);
      continue;
    }
    std::string with = bestLines.back() + "   \xC2\xB7   " + b;
    if (hud.measure(with, bestSize) > 1560 * k) bestLines.push_back(b);
    else bestLines.back() = with;
  }
  if (bestLines.size() > 2) bestLines.resize(2);
  const float bestsH = bestLines.empty() ? 0 : (bestLines.size() == 1 ? 54 : 86) * k;
  // Time in each heart rate zone, as a strip of pills in the zones' colours.
  const std::array<float, kHrZones> inZone = timeInZones(r.samples, r.maxHr);
  float zoned = 0;
  for (float t : inZone) zoned += t;
  const float hrH = zoned >= 1 ? 58 * k : 0;
  // A line about the FTP takes room from the road's profile, as do the bests
  // and a young rider's stickers; with all of them the profile goes.
  const float lift = r.ftp.empty() ? 0 : 40 * k, youngH = r.young ? 90 * k : 0;
  float roadH = 250 * k - lift - (bestsH > 0 ? bestsH + 20 * k : 0) - (r.young ? youngH + 20 * k : 0) - (hrH > 0 ? hrH + 20 * k : 0);
  const bool road = roadH >= 80 * k;
  Rectangle pr{W / 2 - 800 * k, 400 * k, 1600 * k, road ? roadH : 0};
  if (road) hud.panel({pr.x - 20 * k, pr.y - 16 * k, pr.width + 40 * k, pr.height + 32 * k});
  // The strips under it start here.
  const float below = road ? pr.y + pr.height + 28 * k : pr.y - 16 * k;
  if (road && r.samples.size() >= 2 && r.samples.back().distance > 10) {
    float lo = r.samples[0].elevation, hi = lo;
    for (auto& s : r.samples) lo = std::min(lo, s.elevation), hi = std::max(hi, s.elevation);
    hi = std::max(hi, lo + 30);
    const float dist = r.samples.back().distance, base = pr.y + pr.height - 30 * k, span = pr.height - 60 * k;
    const int cols = 200;
    size_t j = 0;
    auto elevAt = [&](float d) {
      while (j + 1 < r.samples.size() && r.samples[j + 1].distance < d) j++;
      const RideSample &a = r.samples[j], &c = r.samples[std::min(j + 1, r.samples.size() - 1)];
      float f = c.distance > a.distance ? std::clamp((d - a.distance) / (c.distance - a.distance), 0.0f, 1.0f) : 0;
      return a.elevation + (c.elevation - a.elevation) * f;
    };
    float prevE = elevAt(0);
    for (int i = 0; i < cols; i++) {
      float d1 = dist * float(i + 1) / cols, e1 = elevAt(d1);
      float grade = (e1 - prevE) / (dist / cols) * 100;
      float xa = pr.x + pr.width * float(i) / cols, xb = pr.x + pr.width * float(i + 1) / cols;
      float ya = base - (prevE - lo) / (hi - lo) * span, yb = base - (e1 - lo) / (hi - lo) * span;
      Color c = Hud::gradeColour(grade);
      DrawTriangle({xa, ya}, {xa, base}, {xb, base}, c);
      DrawTriangle({xa, ya}, {xb, base}, {xb, yb}, c);
      prevE = e1;
    }
    std::snprintf(b[0], 32, "%d m", int(std::lround(hi)));
    hud.text(b[0], pr.x + 8 * k, pr.y + 4 * k, 22 * k, kSoft);
    std::snprintf(b[0], 32, "%.1f km", dist / 1000);
    hud.text(b[0], pr.x + pr.width - 8 * k, base + 4 * k, 22 * k, kSoft, -1);
  } else if (road) {
    hud.text("Too short a ride to draw", pr.x + pr.width / 2, pr.y + pr.height / 2 - 16 * k, 30 * k, kSoft, 1);
  }

  if (!bestLines.empty()) {
    Rectangle br{pr.x - 20 * k, below, pr.width + 40 * k, bestsH};
    hud.panel(br, Color{255, 236, 170, 240});
    for (size_t i = 0; i < bestLines.size(); i++)
      hud.text((i == 0 && r.newBests > 0 ? (r.newBests == 1 ? "New best!   " : "New bests!   ") : "") + bestLines[i], W / 2,
                br.y + (10 + 34 * float(i)) * k, bestSize, kInk, 1);
  }
  if (hrH > 0) {
    Rectangle zr{pr.x - 20 * k, below + (bestsH > 0 ? bestsH + 20 * k : 0), pr.width + 40 * k, hrH};
    hud.panel(zr);
    float x = zr.x + 26 * k;
    hud.text("Heart rate", x, zr.y + 13 * k, 28 * k, kSoft);
    x += hud.measure("Heart rate", 28 * k) + 24 * k;
    for (int z = 1; z <= kHrZones; z++) {
      float t = inZone[size_t(z - 1)];
      if (t < 1) continue;
      std::string l = std::string(hrZoneName(z, r.young)) + " " + clockText(t);
      float w = hud.measure(l, 26 * k) + 30 * k;
      Color c = Hud::hrZoneColour(z);
      DrawRectangleRounded({x, zr.y + 9 * k, w, 40 * k}, 0.5f, 6, c);
      hud.text(l, x + w / 2, zr.y + 15 * k, 26 * k, WHITE, 1);
      x += w + 12 * k;
    }
    if (!r.hrNote.empty()) hud.text(r.hrNote, zr.x + zr.width - 26 * k, zr.y + 15 * k, 26 * k, kInk, -1);
  }
  if (r.young) {
    // What this ride earned, for turning up; then the week, or a rest day.
    Rectangle sr{pr.x - 20 * k, below + (bestsH > 0 ? bestsH + 20 * k : 0) + (hrH > 0 ? hrH + 20 * k : 0), pr.width + 40 * k, youngH};
    hud.panel(sr);
    if (r.stickers.empty()) {
      hud.text(r.weekNote.empty() ? "Every ride counts towards your next sticker" : r.weekNote, W / 2, sr.y + 26 * k,
                34 * k, kInk, 1);
    } else {
      std::string head = r.stickers.size() == 1 ? "New sticker!" : "New stickers!";
      float x = sr.x + 30 * k;
      hud.text(head, x, sr.y + 10 * k, 34 * k, kAccent);
      if (!r.weekNote.empty()) hud.text(r.weekNote, x, sr.y + 54 * k, 22 * k, kSoft);
      x += std::max(hud.measure(head, 34 * k), r.weekNote.empty() ? 0.0f : hud.measure(r.weekNote, 22 * k)) + 40 * k;
      for (size_t i = 0; i < r.stickers.size() && x < sr.x + sr.width - 200 * k; i++) {
        const Sticker& st = allStickers()[size_t(r.stickers[i])];
        drawSticker(st, {x + 38 * k, sr.y + sr.height / 2}, 36 * k, true, hud);
        hud.text(st.name, x + 86 * k, sr.y + 30 * k, 30 * k, kInk);
        x += 86 * k + hud.measure(st.name, 30 * k) + 36 * k;
      }
    }
  }

  return 700 * k - lift;
}

float drawFeel(const RideResults& r, const Hud& hud, float y) {
  const float W = float(GetScreenWidth()), k = GetScreenHeight() / 1080.0f;
  hud.textOnPill("How did that feel?", W / 2, y, 40 * k);
  const char* answers[] = {"Too easy", "About right", "Too hard"};
  const float bw = 300 * k, bh = 84 * k, bx0 = W / 2 - (3 * bw + 2 * 30 * k) / 2, by = y + 70 * k;
  for (int i = 0; i < 3; i++) {
    const Rectangle b{bx0 + float(i) * (bw + 30 * k), by, bw, bh};
    const bool on = int(r.feel) - 1 == i;
    hud.panel(b, on ? Color{31, 143, 214, 255} : Color{255, 252, 245, 225});
    hud.text(answers[i], b.x + bw / 2, b.y + 22 * k, 38 * k, on ? WHITE : kInk, 1);
  }
  const std::string note = nextTimeNote(r.adjust, r.adjustNow, r.feel);
  if (!note.empty()) hud.textOnPill(note, W / 2, by + bh + 22 * k, 26 * k);
  return by + bh + 76 * k;
}

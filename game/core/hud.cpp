#include "hud.h"

#include <cstdlib>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "hr_zones.h"
#include "legible.h"
#include "paths.h"

const Color kChalk{245, 241, 230, 255}, kDim{211, 214, 200, 255}, kSun{255, 201, 60, 255}, kNight{20, 33, 27, 255};

namespace {
// The font's line (ascent to descent) in ems, which is what draw2d's text
// size is; and how far above a one-em line it starts.
constexpr float kLine = 1.33f, kAbove = (kLine - 1) / 2;
Color with(Color c, float alpha) { return ColorAlpha(c, alpha * float(c.a) / 255); }
bool isDigit(char c) { return c >= '0' && c <= '9'; }
}  // namespace

void Hud::load() {
  const std::string path = dataRoot() + "/assets/fonts/NationalPark-SemiBold.ttf";
  // Printable ASCII plus the middle dot, the degree and copyright signs.
  int cps[98];
  int n = 0;
  for (int c = 32; c < 127; c++) cps[n++] = c;
  cps[n++] = 0xB7;
  cps[n++] = 0xA9;  // (the map data's credit)
  cps[n++] = 0xB0;
  font_ = LoadFontEx(path.c_str(), 80, cps, n);
  SetTextureFilter(font_.texture, TEXTURE_FILTER_BILINEAR);
  fontSmall_ = LoadFontEx(path.c_str(), 40, cps, n);
  SetTextureFilter(fontSmall_.texture, TEXTURE_FILTER_BILINEAR);
  const int big[] = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '.', '-'};
  fontDigits_ = LoadFontEx(path.c_str(), 200, big, int(sizeof big / sizeof *big));
  SetTextureFilter(fontDigits_.texture, TEXTURE_FILTER_BILINEAR);
  LoadPictures((dataRoot() + "/assets/ui/places.jpg").c_str());
}

void Hud::unload() {
  UnloadFont(font_);
  UnloadFont(fontSmall_);
  UnloadFont(fontDigits_);
}

float screenK() { return float(GetScreenHeight()) / 1080.0f; }
float hudK() { return screenK() * 0.66f; }

// Steepness, over the hills and the grade: easy road is chalk, climbs warm
// up from yellow to dark red, downhill is a cool blue.
Color Hud::gradeColour(float g) {
  if (g < -1) return {125, 184, 224, 160};
  if (g < 3) return {245, 241, 230, 87};
  if (g < 6) return {240, 189, 63, 255};
  if (g < 9) return {234, 129, 48, 255};
  if (g < 12) return {214, 69, 47, 255};
  return {150, 40, 74, 255};
}

Color Hud::zoneColour(int z) {
  switch (z) {
    case 1: return {195, 200, 192, 255};  // recovery: grey
    case 2: return {90, 167, 230, 255};   // endurance: blue
    case 3: return {105, 192, 122, 255};  // tempo: green
    case 4: return {240, 189, 63, 255};   // threshold: yellow
    case 5: return {239, 139, 58, 255};   // VO2 max: orange
    case 6: return {232, 86, 63, 255};    // anaerobic: red
    case 7: return {176, 122, 224, 255};  // sprint: purple
    default: return kDim;
  }
}

Color Hud::hrZoneColour(int z) {
  switch (z) {
    case 1: return {195, 200, 192, 255};  // recovery: grey
    case 2: return {90, 167, 230, 255};   // easy: blue
    case 3: return {105, 192, 122, 255};  // aerobic: green
    case 4: return {239, 139, 58, 255};   // threshold: orange
    case 5: return {232, 86, 63, 255};    // maximum: red
    default: return kDim;
  }
}

float Hud::measure(const std::string& s, float size) const { return MeasureTextEx(fontFor(size), s.c_str(), size * kLine, 0).x; }

void Hud::text(const std::string& s, float x, float y, float size, Color col, int align) const {
  float w = measure(s, size);
  float px = align < 0 ? x - w : (align > 0 ? x - w / 2 : x);
  DrawTextEx(fontFor(size), s.c_str(), {px, y - kAbove * size}, size * kLine, 0, col);
}

void Hud::textOnScene(const std::string& s, float x, float y, float size, Color col, int align) const {
  const float w = measure(s, size), px = align < 0 ? x - w : (align > 0 ? x - w / 2 : x);
  // Four copies round the words, a little low, in the halo colour faded
  // with the words; then the words.
  const float r = std::max(1.5f, size * 0.035f);
  const Color h = with(legible::kHalo, 0.45f * float(col.a) / 255);
  for (int i = 0; i < 4; i++) text(s, px + (i % 2 ? r : -r), y + (i / 2 ? r * 1.6f : -r * 0.4f), size, h);
  text(s, px, y, size, col);
}

float Hud::digitsWidth(const Font& f, const std::string& s, float size) const {
  const float zero = MeasureTextEx(f, "0", size * kLine, 0).x;
  float w = 0;
  for (char c : s) w += isDigit(c) ? zero : MeasureTextEx(f, std::string(1, c).c_str(), size * kLine, 0).x;
  return w;
}

void Hud::digits(const Font& f, const std::string& s, float x, float y, float size, Color col) const {
  const float zero = MeasureTextEx(f, "0", size * kLine, 0).x;
  for (char c : s) {
    const std::string one(1, c);
    const float w = MeasureTextEx(f, one.c_str(), size * kLine, 0).x, slot = isDigit(c) ? zero : w;
    DrawTextEx(f, one.c_str(), {x + (slot - w) / 2, y - kAbove * size}, size * kLine, 0, col);
    x += slot;
  }
}

float Hud::number(const std::string& value, const std::string& unit, float x, float y, float size, float unitSize, int align) const {
  const Font& f = size >= 100 * screenK() && fontDigits_.texture.id ? fontDigits_ : fontFor(size);
  const float vw = digitsWidth(f, value, size), gap = unit.empty() ? 0 : unitSize * 0.22f, w = vw + gap + (unit.empty() ? 0 : measure(unit, unitSize));
  const float x0 = align < 0 ? x - w : align > 0 ? x - w / 2 : x, r = std::max(1.5f, std::min(4 * screenK(), size * 0.035f));
  for (int i = 0; i < 4; i++)
    digits(f, value, x0 + (i % 2 ? r : -r), y + (i / 2 ? r * 1.6f : -r * 0.4f), size, with(legible::kHalo, 0.45f));
  digits(f, value, x0, y, size, kChalk);
  // (On the number's baseline: the letters' feet are 0.86 em down a line.)
  if (!unit.empty()) textOnScene(unit, x0 + vw + gap, y + (size - unitSize) * 0.86f, unitSize, kDim);
  return w;
}

void Hud::patch(Rectangle r, float feather, float alpha) const {
  const Color in = with(legible::kBand, alpha), out = with(legible::kBand, 0);
  const float x0 = r.x, x1 = r.x + r.width, y0 = r.y, y1 = r.y + r.height, f = feather;
  DrawRectangleRec(r, in);
  DrawQuadGradient({x0, y0 - f}, {x1, y0 - f}, {x1, y0}, {x0, y0}, out, out, in, in);
  DrawQuadGradient({x0, y1}, {x1, y1}, {x1, y1 + f}, {x0, y1 + f}, in, in, out, out);
  DrawQuadGradient({x0 - f, y0}, {x0, y0}, {x0, y1}, {x0 - f, y1}, out, in, in, out);
  DrawQuadGradient({x1, y0}, {x1 + f, y0}, {x1 + f, y1}, {x1, y1}, in, out, out, in);
  const Vector2 corner[4] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  for (int c = 0; c < 4; c++)
    for (int i = 0; i < 6; i++) {
      const float a = PI + (float(c) + float(i) / 6) * PI / 2, b = a + PI / 12;
      const Vector2 p = corner[c], q{p.x + std::cos(a) * f, p.y + std::sin(a) * f}, s{p.x + std::cos(b) * f, p.y + std::sin(b) * f};
      DrawQuadGradient(p, q, s, s, in, out, out, out);
    }
}

void Hud::textOnPill(const std::string& s, float x, float y, float size, Color col) const {
  const float w = measure(s, size), f = size * 1.1f;
  patch({x - w / 2, y, w, size}, f, float(legible::kPill.a) / 255);
  text(s, x, y, size, col, 1);
}

void Hud::band(bool bottom, float tall, float alpha) const {
  // (Quads following a curve, so there's no edge where it ends.)
  const float W = float(GetScreenWidth()), H = float(GetScreenHeight());
  const int n = 12;
  for (int i = 0; i < n; i++) {
    const float t0 = float(i) / n, t1 = float(i + 1) / n;
    // (The top one holds longer: its words sit over the brightest of the picture, the sky.)
    auto shade = [&](float t) { return with(legible::kBand, alpha * (bottom ? std::pow(1 - t, 1.6f) : 1 - t * t * (3 - 2 * t))); };
    const Color a = shade(t0), b = shade(t1);
    const float y0 = bottom ? H - tall * t1 : tall * t0, y1 = bottom ? H - tall * t0 : tall * t1;
    const Color up = bottom ? b : a, down = bottom ? a : b;
    DrawQuadGradient({0, y0}, {W, y0}, {W, y1}, {0, y1}, up, up, down, down);
  }
}

void Hud::titleBand() const {
  // A few gradient quads following legible::bandAlpha down the screen.
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth()), step = 20;
  for (float y = 0; y < legible::kBandEnd; y += step) {
    Color a = legible::kBand, b = legible::kBand;
    a.a = (unsigned char)legible::bandAlpha(y);
    b.a = (unsigned char)legible::bandAlpha(y + step);
    int y0 = int(std::lround(y * k)), y1 = int(std::lround((y + step) * k));
    DrawRectangleGradientV(0, y0, int(W), y1 - y0, a, b);
  }
}

void Hud::textFit(const std::string& s, float x, float y, float size, float width, Color col, int align) const {
  float w = measure(s, size);
  float sz = w > width && w > 0 ? size * width / w : size;
  text(s, x, y + (size - sz) * 0.5f, sz, col, align);
}

void Hud::panel(Rectangle r, Color fill) const { DrawRectangleRec(r, fill); }

void Hud::row(Rectangle r, bool on) const { DrawRectangleRec(r, on ? kChalk : Color{12, 20, 16, 200}); }

Color Hud::rowInk(bool on, bool quiet) { return on ? quiet ? Color{70, 84, 76, 255} : kNight : quiet ? kDim : kChalk; }

void Hud::heading(const std::string& title, const std::string& sub) const {
  const float k = screenK();
  titleBand();
  band(true, 220 * k, 0.85f);  // (under the hints)
  textOnScene(title, kMargin * k, 48 * k, 64 * k, kChalk);
  if (!sub.empty()) textOnScene(sub, kMargin * k, 124 * k, 32 * k, kDim);
}

void Hud::button(const std::string& letter, float x, float y, float size) const {
  const float r = size * 0.72f, cy = y + size / 2;
  DrawCircleV({x + r, cy}, r, Color{12, 20, 16, 150});
  DrawRing({x + r, cy}, r - size * 0.09f, r, 0, 360, 32, kChalk);
  text(letter, x + r, y + size * 0.05f, size * 0.9f, kChalk, 1);
}

void Hud::hints(const std::string& s, float x) const {
  const float k = screenK(), size = 30 * k, y = 1012 * k;
  // (Smaller if they'd run off the right edge.)
  for (size_t from = 0; from < s.size();) {
    size_t to = s.find("   ", from);
    if (to == std::string::npos) to = s.size();
    const std::string one = s.substr(from, to - from);
    const size_t colon = one.find(": ");
    if (colon == 1) {
      button(one.substr(0, 1), x, y, size);
      x += size * 1.44f + 12 * k;
      textOnScene(one.substr(3), x, y, size, kChalk);
      x += measure(one.substr(3), size);
    } else {
      textOnScene(one, x, y, size, kDim);
      x += measure(one, size);
    }
    x += 44 * k;
    from = s.find_first_not_of(' ', to);
    if (from == std::string::npos) break;
  }
}

void Hud::hills(const std::vector<float>& h, float length, Rectangle r, float line, float here) const {
  const int n = int(h.size()) - 1;
  if (n < 1 || length <= 0) return;
  const float lo = *std::min_element(h.begin(), h.end()), hi = std::max(lo + 30, *std::max_element(h.begin(), h.end()));
  const float base = r.y + r.height, foot = 8 * screenK(), span = r.height - foot;
  auto at = [&](int i) { return Vector2{r.x + r.width * float(i) / float(n), base - foot - (h[size_t(i)] - lo) / (hi - lo) * span}; };
  // Coloured in stretches of a few steps, so a rough trail isn't a barcode.
  const int step = std::max(1, n / 32);
  for (int i = 0; i < n; i++) {
    const int a = i / step * step, b = std::min(n, a + step);
    const Color c = gradeColour((h[size_t(b)] - h[size_t(a)]) / (length * float(b - a) / float(n)) * 100);
    const Vector2 p = at(i), q = at(i + 1);
    DrawQuadGradient(p, q, {q.x, base}, {p.x, base}, c, c, c, c);
  }
  Vector2 me{};
  if (here >= 0) {
    const float f = std::clamp(here, 0.0f, 1.0f) * float(n);
    const int m = std::min(n - 1, int(f));
    const Vector2 p = at(m), q = at(m + 1);
    me = {p.x + (q.x - p.x) * (f - float(m)), p.y + (q.y - p.y) * (f - float(m))};
    const Color gone = with(kNight, 0.55f);
    for (int i = 0; i < m; i++) DrawQuadGradient(at(i), at(i + 1), {at(i + 1).x, base}, {at(i).x, base}, gone, gone, gone, gone);
    DrawQuadGradient(p, me, {me.x, base}, {p.x, base}, gone, gone, gone, gone);
  }
  if (line > 0) {
    for (int i = 0; i < n; i++) DrawLineEx(at(i), at(i + 1), line, kChalk);
    for (int i = 1; i < n; i++) DrawCircleV(at(i), line / 2, kChalk);  // (their joints)
  }
  if (here >= 0) {
    const float k = screenK();
    DrawCircleV(me, 15 * k, kNight);
    DrawCircleV(me, 11 * k, kSun);
  }
}

void Hud::toast(const std::string& title, const std::string& sub, float secs) {
  if (std::getenv("TRAINER_NO_TOAST")) return;  // for pictures of the land
  toastTitle_ = title;
  toastSub_ = sub;
  toastLeft_ = toastTotal_ = secs;
}

// A passing message in the middle of the screen: a new interval, a summit.
void Hud::drawToast() {
  if (toastLeft_ <= 0) return;
  toastLeft_ -= GetFrameTime();
  const float k = screenK(), W = float(GetScreenWidth());
  const float a = std::clamp(std::min(toastTotal_ - toastLeft_, toastLeft_) * 3.0f, 0.0f, 1.0f), top = (370 - (1 - a) * 24) * k;
  const float w = std::max(measure(toastTitle_, 84 * k), measure(toastSub_, 34 * k)), tall = (toastSub_.empty() ? 84 : 140) * k;
  patch({W / 2 - w / 2, top, w, tall}, 120 * k, 0.62f * a);
  text(toastTitle_, W / 2, top, 84 * k, ColorAlpha(kChalk, a), 1);
  if (!toastSub_.empty()) text(toastSub_, W / 2, top + 106 * k, 34 * k, ColorAlpha(kDim, a), 1);
}

void Hud::ghost(const std::string& s, bool ahead) const {
  const float k = screenK();
  textOnScene(s, kMargin * k, 156 * k, 30 * k, ahead ? kSun : kDim);
}

void Hud::draw(const Course& c, const Ride& r, int stage, float difficulty, float ftp,
               const std::string& trainerNote, const HudGuide* guide) {
  const float W = float(GetScreenWidth()), k = screenK(), L = kMargin * k, R = W - kMargin * k, mid = W / 2;
  char buf[96];
  const bool young = guide && guide->young;
  const float power = guide && guide->power >= 0 ? guide->power : r.power;
  float into = 0, left = 0;
  const Segment* seg = c.segmentAt(r.s, &into, &left);
  const bool step = seg && seg->target != 0 && (ftp > 0 || seg->target < 0);  // a part of a workout, with a power to ride at
  band(false, (step ? 460 : 320) * k, 0.82f);  // (down past the last words: over a sunlit cloud or snow they were pale on pale)
  band(true, 470 * k, 0.88f);

  // Where this is, top left; how far and how long, top right.
  const float side = 560 * k;  // (clear of the workout's words in the middle)
  std::string sub = "Stage " + std::to_string(stage + 1);
  if (seg && !seg->label.empty()) {
    sub += "  \xC2\xB7  " + seg->label;
    if (!step) {
      if (left < 950) std::snprintf(buf, sizeof buf, ", %d m left", int(std::lround(left / 10)) * 10);
      else std::snprintf(buf, sizeof buf, ", %.1f km left", left / 1000);
      sub += buf;
    }
  }
  const float subSize = std::min(30 * k, 30 * k * side / std::max(1.0f, measure(sub, 30 * k)));
  textOnScene(c.name, L, 54 * k, std::min(50 * k, 50 * k * side / std::max(1.0f, measure(c.name, 50 * k))), kChalk);
  textOnScene(sub, L, 114 * k, subSize, kChalk);
  const int t = int(r.time);
  if (young) {
    std::snprintf(buf, sizeof buf, "%.1f", r.distance / 1000);
    number(buf, "km", R, 54 * k, 50 * k, 34 * k, -1);
    textOnScene(t < 60 ? "Just started" : t < 120 ? "1 minute" : std::to_string(t / 60) + " minutes", R, 114 * k, 30 * k, kChalk, -1);
  } else {
    if (t >= 3600) std::snprintf(buf, sizeof buf, "%d:%02d:%02d", t / 3600, t / 60 % 60, t % 60);
    else std::snprintf(buf, sizeof buf, "%d:%02d", t / 60, t % 60);
    number(buf, "", R, 54 * k, 50 * k, 30 * k, -1);
    std::snprintf(buf, sizeof buf, "%.1f km    %d m climbed", r.distance / 1000, int(std::lround(r.climbed)));
    textOnScene(buf, R, 114 * k, 30 * k, kChalk, -1);
  }

  // What this part of a structured workout asks for, top middle: how long
  // is left of it and at what power, a bar that fills, what comes next.
  const int want = step && seg->target > 0 ? int(std::lround(ftp * seg->target / 100 / 5) * 5) : 0;
  if (step) {
    const StepInfo* st = guide && guide->step.valid ? &guide->step : nullptr;
    const std::string ask = want == 0 ? "Flat out!" : young ? seg->label : "Ride at " + std::to_string(want) + " W";
    if (st) {
      number(countdownText(st->left), "", mid, 48 * k, 88 * k, 30 * k, 1);
      textOnScene(want == 0 ? "left, flat out!" : young ? "left" : "left at " + std::to_string(want) + " W", mid, 146 * k, 34 * k, kChalk, 1);
      const Rectangle bar{mid - 300 * k, 196 * k, 600 * k, 12 * k};
      DrawRectangleRec(bar, with(kChalk, 0.3f));
      DrawRectangleRec({bar.x, bar.y, bar.width * std::clamp(st->progress, 0.0f, 1.0f), bar.height}, kSun);
      if (st->hasNext) {
        std::string nx = "Next: " + (st->nextLabel.empty() ? std::string("free ride") : st->nextLabel);
        if (st->nextTarget > 0 && ftp > 0 && !young) {
          std::snprintf(buf, sizeof buf, "%d W", int(std::lround(ftp * st->nextTarget / 100 / 5) * 5));
          if (st->nextLabel.find(buf) == std::string::npos) nx += std::string(", ") + buf;  // (a ramp step names its own)
        } else if (st->nextTarget < 0) {
          nx += ", flat out";
        }
        if (st->nextTarget != 0) nx += ", about " + countdownText(st->nextSecs);
        textOnScene(nx, mid, 224 * k, 30 * k, kChalk, 1);
      }
    } else {
      textOnScene(ask, mid, 60 * k, 64 * k, kChalk, 1);
    }
  }

  // The rider, bottom left: power, and under it the zone it's in, or how
  // near the workout's power it is.
  if (young) {
    // (Words, no numbers to chase.)
    const int z = guide->zone;
    const bool pedalling = power > 5 && r.cadence > 1;
    textOnScene(!pedalling ? r.v > 1 ? "Rolling" : "Ready?" : z >= 5 ? "Super strong" : z >= 4 ? "Working hard" : "Going well", L, 884 * k, 84 * k, kChalk);
    textOnScene(!pedalling ? r.v > 1 ? "Have a breather" : "Pedal to go" : z > 0 ? z <= 1 ? "Easy pedalling" : z <= 3 ? "Steady pedalling" : "Hard pedalling" : "Keep it up", L, 984 * k,
                34 * k, kDim);
  } else {
    number(std::to_string(int(std::lround(power))), "W", L, 806 * k, 150 * k, 51 * k);
    const float bw = 330 * k, y = 974 * k;
    if (want > 0) {
      // A level: the ring is the power asked for, the mark is the rider.
      const float close = std::max(10.0f, float(want) * 0.05f), off = power - float(want), c0 = L + bw / 2;
      const float px = bw / 2 / (close * 5);  // (so the ring is as wide as "on it")
      DrawRectangleRec({L, y, bw, 12 * k}, with(kChalk, 0.34f));
      const float rw = close * px;
      for (const Rectangle& e : {Rectangle{c0 - rw, y - 7 * k, 2 * rw, 4 * k}, Rectangle{c0 - rw, y + 15 * k, 2 * rw, 4 * k},
                                 Rectangle{c0 - rw, y - 7 * k, 4 * k, 26 * k}, Rectangle{c0 + rw - 4 * k, y - 7 * k, 4 * k, 26 * k}})
        DrawRectangleRec(e, kChalk);
      DrawRectangleRec({std::clamp(c0 + off * px, L, L + bw) - 6 * k, y - 12 * k, 12 * k, 36 * k}, kSun);
      const int by = int(std::lround(std::fabs(off)));
      const bool on = std::fabs(off) <= close;
      textOnScene(on ? "On target" : (off < 0 ? "Push on, " : "Ease off, ") + std::to_string(by) + (off < 0 ? " W more" : " W less"), L, 1008 * k, 34 * k,
                  on ? kChalk : kSun);
    } else if (guide && guide->zone > 0) {
      const float gap = 8 * k, w = (bw - 6 * gap) / 7;
      for (int i = 1; i <= 7; i++) {
        const bool on = i == guide->zone;
        DrawRectangleRec({L + float(i - 1) * (w + gap), y - (on ? 5 * k : 0), w, (on ? 20 : 10) * k}, on ? zoneColour(i) : with(kChalk, 0.34f));
      }
      textOnScene("Zone " + std::to_string(guide->zone) + ", " + zoneName(guide->zone, false), L, 1004 * k, 30 * k, kChalk);
    }
  }

  // The heart, when a strap is giving a rate, in its zone's colour.
  if (r.heartRate > 0) {
    const int z = guide ? guide->hrZone : 0;
    const Color zc = z > 0 ? hrZoneColour(z) : kChalk;
    const float x = (young ? 72 : 452) * k, y = (young ? 838 : 980) * k, hx = x + 18 * k, hy = y + 14 * k, rr = 10 * k;
    DrawCircleV({hx - rr * 0.92f, hy}, rr, zc);
    DrawCircleV({hx + rr * 0.92f, hy}, rr, zc);
    DrawTriangle({hx - rr * 1.75f, hy + rr * 0.5f}, {hx, hy + rr * 2.5f}, {hx + rr * 1.75f, hy + rr * 0.5f}, zc);
    DrawTriangle({hx - rr * 1.75f, hy + rr * 0.5f}, {hx, hy - rr * 0.4f}, {hx + rr * 1.75f, hy + rr * 0.5f}, zc);
    if (young && z > 0) textOnScene(hrZoneWhat(z, true), x + 48 * k, y + 2 * k, 30 * k, kDim);
    else number(std::to_string(int(std::lround(r.heartRate))), "bpm", x + 48 * k, y, 44 * k, 30 * k);
  }

  // The hill, bottom right: how steep, drawn as steep; and the speed and
  // the cadence under it.
  const float g = c.gradeAt(r.s);
  if (young) {
    // What this is, and what comes after it.
    auto kind = [](float x) { return x < -1 ? -1 : x < 1.5f ? 0 : 1; };
    const int now = kind(g);
    textOnScene(now < 0 ? "Downhill" : now == 0 ? "Flat" : g > 7 ? "Steep hill" : "Uphill", R, 884 * k, 84 * k, kChalk, -1);
    float s = r.s, from = 0;
    int then = now;
    // (Something of a different sort that lasts 40 m or more.)
    for (; s < c.length && s < r.s + 1500; s += 10) {
      const int x = kind(c.gradeAt(s));
      if (x == now) then = now;
      else if (x != then) then = x, from = s;
      else if (s - from >= 40) break;
    }
    std::string next;
    if (then == now || s >= c.length || s >= r.s + 1500) next = c.length - r.s < 1500 ? "Then the end of the stage" : "For a good while yet";
    else {
      float end = from;
      while (end < c.length && kind(c.gradeAt(end)) == then) end += 10;
      const bool lots = end - from > 400;
      next = then < 0 ? lots ? "Then a long way down" : "Then down again" : then > 0 ? lots ? "Then a big climb" : "Then up a hill" : "Then it's flat";
    }
    textOnScene(next, R, 984 * k, 34 * k, kDim, -1);
  } else {
    std::snprintf(buf, sizeof buf, "%.1f", std::fabs(g) < 0.05f ? 0.0f : g);
    const float gw = number(buf, "%", R, 806 * k, 150 * k, 51 * k, -1);
    const float x1 = R - gw - 34 * k, x0 = x1 - 150 * k, yb = 926 * k, dy = std::clamp(g, -15.0f, 15.0f) * 4.6f * k;
    Color col = gradeColour(g);
    col.a = std::max<unsigned char>(col.a, 150);
    if (dy >= 0) DrawTriangle({x0, yb}, {x1, yb - dy}, {x1, yb}, col);
    else DrawTriangle({x0, yb + dy}, {x0, yb}, {x1, yb}, col);
    DrawLineEx({x0, yb + std::min(dy, 0.0f)}, {x1, yb - std::max(dy, 0.0f)}, 5 * k, kChalk);
    std::snprintf(buf, sizeof buf, "%.1f", r.v * 3.6f);
    number(buf, "km/h", R, 984 * k, 44 * k, 30 * k, -1);
    number(std::to_string(int(std::lround(r.cadence))), "rpm", R - 240 * k, 984 * k, 44 * k, 30 * k, -1);
  }

  // The stage's hills between them, the rider's place on them, and a bar
  // under each hard part. A line over them for what the trainer is doing.
  const float x0 = mid - (young ? 320 : 250) * k, hw = (young ? 700 : 610) * k;
  const Rectangle pr{x0, 892 * k, hw, 140 * k};
  std::vector<float> profile(161);
  for (int i = 0; i <= 160; i++) profile[size_t(i)] = c.heightAt(c.length * float(i) / 160);
  const float here = std::clamp(r.s / std::max(1.0f, c.length), 0.0f, 1.0f);
  hills(profile, c.length, pr, 4 * k, here);
  float a = 0;
  for (const Segment& sg : c.segments) {
    if (sg.effort) {
      const float xa = pr.x + pr.width * a / c.length, xb = pr.x + pr.width * std::min(1.0f, (a + sg.length) / c.length);
      DrawRectangleRec({xa, pr.y + pr.height + 5 * k, xb - xa, 5 * k}, kSun);
    }
    a += sg.length;
  }
  std::string note = trainerNote;
  Color noteCol = kDim;
  if (note.empty() && std::fabs(difficulty - 1) > 0.01f) {
    // With the difficulty turned down (or up), what the legs feel.
    std::snprintf(buf, sizeof buf, "Difficulty %d%%, feels %.1f%%", int(std::lround(difficulty * 100)), feltGrade(g, difficulty));
    note = buf;
  }
  // ERG and a low cadence: spin up before the trainer bogs the legs down.
  if (guide && guide->cadenceHint) note = "Spin a little faster: 85 to 95 rpm", noteCol = kSun;
  if (!note.empty()) textOnScene(note, pr.x + pr.width / 2, 828 * k, std::min(30 * k, 30 * k * 760 * k / std::max(1.0f, measure(note, 30 * k))), noteCol, 1);

  drawToast();
}

void Hud::framePanel(const std::vector<std::string>& lines) const {
  if (lines.empty()) return;
  float k = hudK(), size = 22 * k, gap = 28 * k, w = 0;
  for (const std::string& l : lines) w = std::max(w, measure(l, size));
  w += 28 * k;
  // At the right, between the bands.
  float h = gap * float(lines.size()) + 18 * k, x = GetScreenWidth() - w - 20 * k, y = GetScreenHeight() * 0.62f - h;
  panel({x, y, w, h});
  for (size_t i = 0; i < lines.size(); i++) text(lines[i], x + 14 * k, y + 10 * k + gap * float(i), size, kChalk);
}

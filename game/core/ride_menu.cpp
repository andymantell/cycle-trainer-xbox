#include "ride_menu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "biome.h"
#include "ftp.h"
#include "legible.h"

namespace {
float K() { return GetScreenHeight() / 1080.0f; }
const Color kCard{255, 252, 245, 235}, kCardOn{255, 255, 255, 250};
// Where the cards start, under the title.
const float kCardsTop = 240;
}  // namespace

void RideMenu::open() {
  mode_ = profile().lastCard == kClassicCard ? 0 : profile().lastCard;
  cursor_ = 0;
}

void RideMenu::title(const std::string& t, const std::string& sub) {
  float k = K(), W = float(GetScreenWidth());
  hud_.titleBand();
  hud_.textOnScene(t, W / 2, 70 * k, 84 * k, WHITE, 1);
  if (!sub.empty()) hud_.textOnScene(sub, W / 2, 170 * k, 30 * k, {255, 255, 255, 235}, 1);
}

void RideMenu::hint(const std::string& h) {
  float k = K(), W = float(GetScreenWidth()), H = float(GetScreenHeight());
  float w = hud_.measure(h, 24 * k) + 60 * k;
  hud_.panel({W / 2 - w / 2, H - 80 * k, w, 50 * k});
  hud_.text(h, W / 2, H - 68 * k, 24 * k, kSoft, 1);
}

MenuResult RideMenu::frame(const Input& in) {
  float k = K(), W = float(GetScreenWidth());
  title("What's the ride?", "");
  // Who's riding, under the title.
  std::string sub = profile().name + "  \xC2\xB7  FTP " + std::to_string(int(profile().ftp)) + " W";
  float sw = hud_.measure(sub, 28 * k) + 50 * k;
  hud_.panel({W / 2 - sw / 2, 164 * k, sw, 46 * k}, {38, 44, 56, 170});
  hud_.text(sub, W / 2, 172 * k, 28 * k, Color{200, 235, 255, 255}, 1);
  const char* names[kRideCards] = {"Big climb", "Rolling hills", "Intervals", "Random", "Col des Marmottes",
                                   "Sweet spot", "Pyramid", "Over-unders", "30/30s", "Tempo", "Sprints", "Endurance", "Recovery",
                                   "FTP ramp test"};
  const char* blurbs[kRideCards] = {
      "One long climb to a col, then down and away", "Ups and downs, with rests on the descents",
      "Steep efforts, easy road between", "Hills of every sort, with an easy stretch every few minutes",
      "The first course, as made", "Long steady climbs just under threshold (88 to 94% of FTP)",
      "Sweet spot blocks that shorten each time: 5, 4, 3, 2, 1 minutes",
      "2 minutes under threshold, 2 over, back and forth", "30 seconds hard up a kicker, 30 easy down it, in sets",
      "A long steady false flat at a pace you could hold for ages", "Flat-out sprints of about 10 seconds between gantries",
      "Long and steady on gentle road, at an easy chatting pace (56 to 75% of FTP)",
      "A short, very easy spin on flat road to loosen the legs (under 55% of FTP)",
      "A minute at each step, harder each time, until you can't hold it: sets your FTP"};
  // Young riders get the free-form rides, not the structured ones.
  const bool young = profile().young();
  std::vector<int> cards = young ? std::vector<int>{1, 3} : std::vector<int>{0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13};  // the named routes come later
  int at = int(std::find(cards.begin(), cards.end(), mode_) - cards.begin());
  if (at == int(cards.size())) at = 0, mode_ = cards[0];
  const int nc = int(cards.size());
  if (in.pressed(Action::Right) && cursor_ == 0) mode_ = cards[size_t((at + 1) % nc)];
  if (in.pressed(Action::Left) && cursor_ == 0) mode_ = cards[size_t((at + nc - 1) % nc)];
  // Up to five cards in a row; more go in two smaller rows.
  const bool twoRows = nc > 5;
  const int perRow = twoRows ? (nc + 1) / 2 : nc;
  float cw = std::min((twoRows ? 280 : 330) * k, (W - 80 * k - float(perRow - 1) * (twoRows ? 16 : 24) * k) / float(perRow)), cardH = (twoRows ? 124 : 210) * k, gap = (twoRows ? 16 : 24) * k, y0 = kCardsTop * k;
  float ch = twoRows ? 2 * cardH + gap : cardH;  // the whole block of cards
  for (int ci = 0; ci < nc; ci++) {
    const int i = cards[size_t(ci)];
    const int row = ci / perRow, inRow = row == 0 ? std::min(perRow, nc) : nc - perRow;
    const float x0 = W / 2 - (float(inRow) * cw + float(inRow - 1) * gap) / 2;
    Rectangle r{x0 + float(ci % perRow) * (cw + gap), y0 + float(row) * (cardH + gap), cw, cardH};
    bool on = i == mode_;
    hud_.panel(r, on ? kCardOn : kCard);
    if (on) DrawRectangleRoundedLinesEx(r, 0.2f, 8, (cursor_ == 0 ? 5 : 3) * k, kAccent);
    float nameSize = (twoRows ? 30 : 36) * k;  // smaller where a long name would overrun a narrow card
    nameSize = std::min(nameSize, nameSize * (cw - 24 * k) / std::max(1.0f, hud_.measure(names[i], nameSize)));
    hud_.text(names[i], r.x + cw / 2, r.y + (twoRows ? 16 : 40) * k, nameSize, on ? kInk : kSoft, 1);
    // A little profile sketch for each.
    const float shapes[kRideCards][8] = {
        {0, 0.05f, 0.2f, 0.45f, 0.7f, 0.95f, 0.6f, 0.3f},     {0.2f, 0.5f, 0.3f, 0.6f, 0.35f, 0.55f, 0.25f, 0.45f},
        {0.1f, 0.15f, 0.6f, 0.3f, 0.75f, 0.45f, 0.9f, 0.4f},  {0.3f, 0.6f, 0.2f, 0.8f, 0.5f, 0.4f, 0.7f, 0.2f},
        {0, 0.08f, 0.25f, 0.4f, 0.6f, 0.8f, 0.95f, 1.0f},     {0.1f, 0.4f, 0.3f, 0.6f, 0.5f, 0.8f, 0.7f, 0.6f},
        {0.1f, 0.6f, 0.4f, 0.75f, 0.6f, 0.8f, 0.72f, 0.78f},  {0.2f, 0.35f, 0.6f, 0.7f, 0.95f, 0.6f, 0.4f, 0.3f},
        {0.3f, 0.6f, 0.3f, 0.6f, 0.3f, 0.6f, 0.3f, 0.6f},     {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
        {0.3f, 0.3f, 0.32f, 0.3f, 0.3f, 0.32f, 0.3f, 0.3f},  {0.2f, 0.26f, 0.3f, 0.27f, 0.33f, 0.38f, 0.34f, 0.3f},
        {0.2f, 0.21f, 0.2f, 0.22f, 0.21f, 0.2f, 0.21f, 0.2f},
        {0.05f, 0.08f, 0.2f, 0.32f, 0.45f, 0.6f, 0.78f, 0.95f}};
    const float* shape = shapes[i];
    const float sketchH = (twoRows ? 40 : 70) * k, pad = (twoRows ? 24 : 30) * k;
    for (int j = 0; j < 7; j++) {
      float xa = r.x + pad + j * (cw - 2 * pad) / 7, xb = xa + (cw - 2 * pad) / 7, base = r.y + cardH - (twoRows ? 16 : 30) * k;
      float ya = base - shape[j] * sketchH, yb = base - shape[j + 1] * sketchH;
      Color c = Hud::gradeColour((shape[j + 1] - shape[j]) * 30);
      DrawTriangle({xa, ya}, {xa, base}, {xb, base}, c);
      DrawTriangle({xa, ya}, {xb, base}, {xb, yb}, c);
    }
  }
  // Every setting for the chosen card, kept on the profile so each rider
  // finds the ride as they left it.
  Profile& p = profile();
  WorkoutSpec& w = p.rides[size_t(mode_)];
  w.mode = cardMode(mode_);
  w.ftp = p.ftp;
  w.mass = p.mass();

  std::string blurb = blurbs[mode_];
  if (mode_ == kRampCard) {
    // It ends when the rider does: say how long that should be at their FTP.
    blurb += "  \xC2\xB7  about " + std::to_string(int(std::lround(rampExpectedMinutes(w)))) + " min";
  } else if (mode_ == 2 || mode_ > kClassicCard) {  // no length setting: say what the settings add up to
    WorkoutStream plan(w);
    blurb += "  \xC2\xB7  about " + std::to_string(int(std::lround(plan.plannedMinutes()))) + " min";
  }
  float bw = hud_.measure(blurb, 30 * k) + 60 * k;
  hud_.panel({W / 2 - bw / 2, y0 + ch + 16 * k, bw, 54 * k}, {38, 44, 56, 170});
  hud_.text(blurb, W / 2, y0 + ch + 24 * k, 30 * k, WHITE, 1);

  struct Opt {
    const char* label;
    float* f;  // one of f or i
    int* i;
    float lo, hi, step;
    const char* unit;
    const char* const* names = nullptr;  // words for 0, 1, ... instead of numbers
  };
  static const char* const kRoute[] = {"New", "Same as last"};
  static int sameRoute;  // the bool, as a number to step
  sameRoute = w.sameRoute ? 1 : 0;
  auto num = [](const char* l, int* v, float lo, float hi, float st, const char* u) { return Opt{l, nullptr, v, lo, hi, st, u}; };
  auto real = [](const char* l, float* v, float lo, float hi, float st, const char* u) { return Opt{l, v, nullptr, lo, hi, st, u}; };
  std::vector<Opt> opts;
  if (young) {
    // Fewer, simpler settings, and shorter rides.
    if (mode_ < 4) opts.push_back(num("Length", &w.minutes, 10, 90, 5, "min"));
    if (mode_ == 1) opts.push_back(real("Steepest hill", &w.hillGrade, 2, 12, 0.5f, "%"));
    if (mode_ == 3) opts.push_back(real("Steepest hill", &w.maxGrade, 2, 14, 1, "%"));
  } else switch (mode_) {
    case 0:
      opts.push_back(num("Length", &w.minutes, 15, 180, 5, "min"));
      opts.push_back(real("Easiest ramp", &w.minGrade, 2, 12, 0.5f, "%"));
      opts.push_back(real("Steepest ramp", &w.maxGrade, 3, 15, 0.5f, "%"));
      break;
    case 1:
      opts.push_back(num("Length", &w.minutes, 15, 180, 5, "min"));
      opts.push_back(real("Steepest hill", &w.hillGrade, 2, 12, 0.5f, "%"));
      opts.push_back(num("Warm-up", &w.warmMin, 0, 20, 1, "min"));
      break;
    case 2:
      opts.push_back(num("Efforts", &w.reps, 1, 12, 1, ""));
      opts.push_back(num("Each effort", &w.workMin, 1, 20, 1, "min"));
      opts.push_back(num("Recovery", &w.restMin, 1, 10, 1, "min"));
      opts.push_back(real("Effort power", &w.effortPct, 80, 150, 5, "% FTP"));
      opts.push_back(real("Effort grade", &w.effortGrade, 0, 12, 0.5f, "%"));
      opts.push_back(num("Warm-up", &w.warmMin, 0, 20, 1, "min"));
      opts.push_back(num("Cool-down", &w.coolMin, 0, 20, 1, "min"));
      break;
    case 3:
      opts.push_back(num("Length", &w.minutes, 15, 180, 5, "min"));
      opts.push_back(real("Easiest grade", &w.minGrade, -8, 0, 1, "%"));
      opts.push_back(real("Steepest grade", &w.maxGrade, 2, 14, 1, "%"));
      opts.push_back(num("Hilly stretches", &w.workMin, 1, 20, 1, "min"));
      opts.push_back(num("Easy stretches", &w.restMin, 0, 10, 1, "min"));
      opts.push_back(num("Warm-up", &w.warmMin, 0, 20, 1, "min"));
      break;
    case 5:  // sweet spot
    case 9:  // tempo
      opts.push_back(num("Blocks", &w.reps, 1, 6, 1, ""));
      opts.push_back(num("Each block", &w.workMin, 5, mode_ == 9 ? 120 : 40, 5, "min"));
      opts.push_back(num("Recovery", &w.restMin, 1, 15, 1, "min"));
      opts.push_back(real("Power", &w.effortPct, mode_ == 9 ? 70 : 84, mode_ == 9 ? 92 : 97, 1, "% FTP"));
      opts.push_back(real("Grade", &w.effortGrade, 0, 12, 0.5f, "%"));
      break;
    case 6:  // pyramid
      opts.push_back(num("Longest block", &w.workMin, 2, 10, 1, "min"));
      opts.push_back(real("Power", &w.effortPct, 84, 97, 1, "% FTP"));
      opts.push_back(real("Grade", &w.effortGrade, 0, 12, 0.5f, "%"));
      break;
    case 7:  // over-unders
      opts.push_back(num("Sets", &w.reps, 1, 6, 1, ""));
      opts.push_back(num("Each set", &w.workMin, 4, 24, 2, "min"));
      opts.push_back(num("Recovery", &w.restMin, 1, 15, 1, "min"));
      opts.push_back(real("Under", &w.underPct, 85, 100, 1, "% FTP"));
      opts.push_back(real("Over", &w.effortPct, 100, 120, 1, "% FTP"));
      opts.push_back(real("Grade", &w.effortGrade, 0, 12, 0.5f, "%"));
      break;
    case 8:  // 30/30s
      opts.push_back(num("Sets", &w.reps, 1, 6, 1, ""));
      opts.push_back(num("Efforts a set", &w.setReps, 4, 15, 1, ""));
      opts.push_back(num("Between sets", &w.restMin, 1, 15, 1, "min"));
      opts.push_back(real("Power", &w.effortPct, 100, 150, 5, "% FTP"));
      opts.push_back(real("Kicker grade", &w.effortGrade, 2, 14, 0.5f, "%"));
      break;
    case 10:  // sprints
      opts.push_back(num("Sprints", &w.reps, 2, 15, 1, ""));
      opts.push_back(num("Between", &w.restMin, 1, 10, 1, "min"));
      break;
    case 11:  // endurance
      opts.push_back(num("Length", &w.workMin, 20, 240, 5, "min"));
      opts.push_back(real("Power", &w.effortPct, 56, 75, 1, "% FTP"));
      opts.push_back(real("Grade", &w.effortGrade, 0, 5, 0.5f, "%"));
      break;
    case 12:  // recovery
      opts.push_back(num("Length", &w.workMin, 10, 60, 5, "min"));
      opts.push_back(real("Power", &w.effortPct, 40, 55, 1, "% FTP"));
      break;
    case kRampCard:
      opts.push_back(num("First step", &w.rampStart, 50, 200, 10, "W"));
      opts.push_back(num("Each minute", &w.rampStep, 10, 30, 5, "W more"));
      break;
    default: break;
  }
  if (!young && mode_ > kClassicCard) {
    opts.push_back(num("Warm-up", &w.warmMin, 0, 20, 1, "min"));
    opts.push_back(num("Cool-down", &w.coolMin, 0, 20, 1, "min"));
  }
  static const char* const kBikes[] = {"Road", "Mountain bike"};
  static const char* kScenery[kBiomeCount + 1] = {"Mixed"};  // then every biome by its name
  for (int k = 0; k < kBiomeCount; k++) kScenery[k + 1] = biome(BiomeId(k)).name;
  opts.push_back({"Bike", nullptr, &w.bike, 0, 1, 1, "", kBikes});
  opts.push_back({"Scenery", nullptr, &w.scenery, 0, float(kBiomeCount), 1, "", kScenery});
  // Things to ride over on a trail (obstacle.h): only where the ride has
  // no target powers to hold. Riders under 14 get the gentle ones at most.
  static const char* const kObstacles[] = {"None", "Gentle", "Full"};
  if (young) w.obstacles = std::min(w.obstacles, 1);
  if (w.bike == 1 && !hasTargets(cardMode(mode_)))
    opts.push_back({"Obstacles", nullptr, &w.obstacles, 0, young ? 1.0f : 2.0f, 1, "", kObstacles});
  // How the trainer is used (control.h): hills for everyone; ERG where the
  // ride has target powers; a fixed resistance on any adult ride.
  static const char* const kControlAll[] = {"Hills", "ERG: holds the power", "Fixed resistance"};
  static const char* const kControlNoErg[] = {"Hills", "Fixed resistance"};
  static int control;  // the setting as a step on the row shown
  const bool ergHere = hasTargets(cardMode(mode_));
  if (young) w.control = 0;
  if (!ergHere && w.control == 1) w.control = 0;
  control = ergHere ? w.control : (w.control == 2 ? 1 : 0);
  if (!young) opts.push_back({"Trainer", nullptr, &control, 0, ergHere ? 2.0f : 1.0f, 1, "", ergHere ? kControlAll : kControlNoErg});
  if (w.control == 2) opts.push_back(num("Resistance", &w.resistance, 0, 100, 5, "%"));
  // Difficulty scales the hills, which only hills mode sends to the trainer.
  if (w.control == 0) opts.push_back(num("Difficulty", &w.difficulty, 0, 150, 10, "%"));
  // Intensity scales a session's efforts, whichever way the trainer is used;
  // "too easy" and "too hard" after the ride step it.
  if (hasIntensity(cardMode(mode_))) opts.push_back(num("Intensity", &w.intensity, kMinIntensity, kMaxIntensity, 5, "%"));
  if (mode_ != kClassicCard) opts.push_back({"Route", nullptr, &sameRoute, 0, 1, 1, "", kRoute});

  const int n = int(opts.size()), cols = n > 4 ? 2 : 1, perCol = (n + cols - 1) / cols;
  if (in.pressed(Action::Down)) cursor_ = std::min(n + 1, cursor_ + 1);
  if (in.pressed(Action::Up)) cursor_ = std::max(0, cursor_ - 1);
  float cw2 = cols == 2 ? 640 * k : 760 * k, cgap = 40 * k, rh = (perCol > 5 || twoRows ? 52 : 60) * k;
  float tw = cols * cw2 + (cols - 1) * cgap, ox = W / 2 - tw / 2, oy = y0 + ch + 90 * k;
  hud_.panel({ox - 20 * k, oy - 16 * k, tw + 40 * k, (perCol + 1) * rh + 24 * k}, kCard);
  for (int i = 0; i <= n; i++) {
    bool start = i == n;
    float x = start ? ox : ox + float(i / perCol) * (cw2 + cgap), y = oy + float(start ? perCol : i % perCol) * rh;
    float rw = start ? tw : cw2;
    Rectangle row{x, y, rw, rh - 8 * k};
    bool on = cursor_ == i + 1;
    if (on) DrawRectangleRounded(row, 0.3f, 8, {31, 143, 214, 40});
    if (start) {
      hud_.text("Start riding", x + rw / 2, y + 8 * k, 38 * k, kAccent, 1);
      continue;
    }
    Opt& o = opts[size_t(i)];
    float v = o.f ? *o.f : float(*o.i);
    float dv = (on && in.pressed(Action::Right) ? o.step : 0) - (on && in.pressed(Action::Left) ? o.step : 0);
    v = std::clamp(v + dv, o.lo, o.hi);
    if (o.f) *o.f = v;
    else *o.i = int(std::lround(v));
    char val[48];
    if (o.names) std::snprintf(val, sizeof val, "%s", o.names[int(v)]);
    else if (o.f && std::fmod(o.step, 1.0f) != 0) std::snprintf(val, sizeof val, "%.1f%s%s", v, *o.unit == '%' ? "" : " ", o.unit);
    else std::snprintf(val, sizeof val, "%d%s%s", int(std::lround(v)), *o.unit == '%' || !*o.unit ? "" : " ", o.unit);
    hud_.text(o.label, x + 24 * k, y + 13 * k, 28 * k, kSoft);
    hud_.text(std::string("<  ") + val + "  >", x + rw - 24 * k, y + 9 * k, 34 * k, kInk, -1);
  }
  w.sameRoute = sameRoute == 1;
  if (!young) w.control = ergHere ? control : (control == 1 ? 2 : 0);
  if (young) w.minutes = std::min(w.minutes, 90);
  // Keep a range a range.
  if (mode_ == 0 && w.maxGrade < w.minGrade + 1) w.maxGrade = std::min(15.0f, w.minGrade + 1), w.minGrade = std::min(w.minGrade, w.maxGrade - 1);
  if (mode_ == 3 && w.maxGrade < w.minGrade + 2) w.maxGrade = w.minGrade + 2;

  hint("Left/Right: choose   Up/Down: settings   A: start   In the ride: LB/RB shift, Menu pauses");
  if (in.pressed(Action::Back)) {
    profiles_.save();
    MenuResult r;
    r.back = true;
    return r;
  }
  if (in.pressed(Action::Accept)) {
    if (!w.sameRoute || w.seed <= 1) w.seed = unsigned(2 + std::rand() % (1 << 30));
    p.lastCard = mode_;
    profiles_.save();
    MenuResult r;
    r.start = true;
    r.card = mode_;
    r.spec = w;
    return r;
  }
  return {};
}

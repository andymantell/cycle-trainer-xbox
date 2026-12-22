#include "ride_menu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <utility>

#include "biome.h"
#include "weather.h"
#include "ftp.h"
#include "route.h"
#include "legible.h"
#include "ride_log.h"
#include "today.h"
#include "tour.h"
#include "training.h"

namespace {
float K() { return GetScreenHeight() / 1080.0f; }
const Color kCard{255, 252, 245, 235}, kCardOn{255, 255, 255, 250};
// Where the cards start, under the title.
const float kCardsTop = 240;
const char* const names[kRideCards] = {"Big climb", "Rolling hills", "Intervals", "Random", "Named routes",
                                 "Sweet spot", "Pyramid", "Over-unders", "30/30s", "Tempo", "Sprints", "Endurance", "Recovery",
                                 "FTP ramp test", "Scenery tour", "Today's trail"};
const char* const blurbs[kRideCards] = {
    "One long climb to a col, then down and away", "Ups and downs, with rests on the descents",
    "Steep efforts, easy road between", "Hills of every sort, with an easy stretch every few minutes",
    "Hand-made rides with places to pass and a finish", "Long steady climbs just under threshold (88 to 94% of FTP)",
    "Sweet spot blocks that shorten each time: 5, 4, 3, 2, 1 minutes",
    "2 minutes under threshold, 2 over, back and forth", "30 seconds hard up a kicker, 30 easy down it, in sets",
    "A long steady false flat at a pace you could hold for ages", "Flat-out sprints of about 10 seconds between gantries",
    "Long and steady on gentle road, at an easy chatting pace (56 to 75% of FTP)",
    "A short, very easy spin on flat road to loosen the legs (under 55% of FTP)",
    "A minute at each step, harder each time, until you can't hold it: sets your FTP",
    "Every place and the things in it, a few seconds each, timed: LB/RB skip, B ends",
    "The same trail for everyone, today only"};
// For the bridge's 320 x 240 screen: about 28 characters.
const char* const shortBlurbs[kRideCards] = {
    "One long climb to a col", "Ups and downs", "Steep efforts, easy between", "Hills of every sort",
    "Hand-made, with a finish", "Just under threshold", "Blocks of 5, 4, 3, 2, 1 min", "Under and over threshold",
    "30 s hard, 30 s easy", "A long steady false flat", "Flat-out 10 s sprints", "Easy chatting pace",
    "A very easy spin", "Sets your FTP", "Every place, timed", "One trail, today only"};
// The scenery screen: "Mixed", then each biome in BiomeId's order. The
// words fit the bridge's cards too (about 28 characters).
const char* const kSceneryBlurbs[kBiomeCount + 1] = {
    "Somewhere new every stage", "Pines, chalets and cows", "Woods in autumn colours", "Red rock and juniper",
    "Snow, pines and cabins", "Sea, palms and beach huts", "Olives and cypresses", "Heather and hawthorn",
    "Pine woods and dunes by the sea", "Lava rock and palms", "Jungle and waterfalls", "Acacias and long grass",
    "Sea cliffs and waterfalls", "Lavender fields and olives", "Blossom and cedars", "Cliff paths, coves, gorse", "Bluebells and fresh leaf", "City lights at night"};
// The first of the (at most 16) scenery cards the bridge is sent: a window
// that slides so the picked card is never the last one sent while there are
// more after it (or the first while there are more before it), so paging on
// the bridge reaches every place.
int sceneryWindow(int scenery) { return std::clamp(scenery - 14, 0, std::max(0, sceneryChoices() - 16)); }
// (After the biomes, the real places: each a route through somewhere real.)
const char* sceneryName(int s) {
  if (const Route* r = sceneryRoute(s)) return r->name.c_str();
  return s <= 0 || s > kRideBiomes ? "Mixed" : biome(BiomeId(s - 1)).name;
}
const char* sceneryBlurb(int s) {
  if (sceneryRoute(s)) return "A real trail, mapped";
  return kSceneryBlurbs[std::clamp(s, 0, kRideBiomes)];
}
// The routes as the screen shows them: trails first (what this game is
// for), and for a young rider the gentle ones before those.
std::vector<int> routeOrder(bool young) {
  std::vector<int> o;
  for (int i = 0; i < int(routes().size()) && o.size() < 16; i++) o.push_back(i);
  auto rank = [&](int i) {
    const Route& r = routes()[size_t(i)];
    return (young && !r.gentle ? 2 : 0) + (r.bike == Bike::Mtb ? 0 : 1);
  };
  std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return rank(a) < rank(b); });
  return o;
}
int routeIndex(const std::string& id) {
  for (size_t i = 0; i < routes().size(); i++)
    if (routes()[i].id == id) return int(i);
  return 0;
}
// "Trail, 5.9 km, 210 m up": fits the bridge's cards.
std::string routeSize(const Route& r) {
  char b[64];
  std::snprintf(b, sizeof b, "%s, %.1f km, %d m up", r.bike == Bike::Mtb ? "Trail" : "Road", r.length() / 1000,
                int(std::lround(r.gain() / 10)) * 10);
  return b;
}
// A scenery choice; a real place's also picks the bike its trail is for.
void pickScenery(WorkoutSpec& w, int s) {
  w.scenery = s;
  if (const Route* r = sceneryRoute(s)) w.bike = r->bike == Bike::Mtb ? 1 : 0;
}
}  // namespace

void RideMenu::open() {
  mode_ = profile().lastCard;
  const std::vector<int> cs = cards();
  if (std::find(cs.begin(), cs.end(), mode_) == cs.end()) mode_ = cs[0];
  cursor_ = 0;
  bar_ = Bar::Cards;
  leave_ = false;
  const Profile& p = profile();
  suggest_ = suggestRide(p.id.empty() ? std::vector<RideSummary>{} : loadRides(profiles_.ridesDir(p)), long(std::time(nullptr)), p.ftp,
                         p.young());
}

void RideMenu::takeSuggestion() {
  if (suggest_.card < 0) return;
  mode_ = suggest_.card;
  WorkoutSpec& w = spec();
  if (suggest_.minutes > 0) w.minutes = suggest_.minutes;
  if (suggest_.difficulty > 0) w.difficulty = suggest_.difficulty;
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

std::vector<int> RideMenu::cards() const {
  // Young riders get the free-form rides, not the structured ones.
  if (profiles_.list[size_t(profiles_.last)].young()) return {kTodayCard, 1, 3, kClassicCard};
  return {kTodayCard, 0, 1, 2, 3, kClassicCard, 5, 6, 7, 8, 9, 10, 11, 12, 13, kTourCard};  // (16: all the bridge takes)
}

MenuResult RideMenu::frame(const Input& in, const std::vector<MenuEvent>& touches) {
  bool startNow = false;
  for (const MenuEvent& e : touches) startNow = touch(e) || startNow;
  if (bar_ == Bar::Scenery && !startNow) return mode_ == kClassicCard ? routeScreen(in) : sceneryScreen(in);
  float k = K(), W = float(GetScreenWidth());
  title("What's the ride?", "");
  // Who's riding, under the title.
  if (in.pressed(Action::Camera)) takeSuggestion(), cursor_ = 0;
  std::string sub = profile().name;
  if (!profile().young()) sub += "  \xC2\xB7  FTP " + std::to_string(int(std::lround(profile().ftp))) + " W";
  sub += "  \xC2\xB7  " + std::string(suggest_.card < 0 ? suggest_.why == "you've ridden today" ? "Ridden today: well done"
                                                                                                    : "A good day for a rest: " + suggest_.why
                                                          : "Y picks " + suggest_.what + " (" + suggest_.why + ")");
  const float sw = std::min(W - 80 * k, hud_.measure(sub, 28 * k) + 50 * k);
  hud_.panel({W / 2 - sw / 2, 164 * k, sw, 46 * k}, {38, 44, 56, 170});
  hud_.textFit(sub, W / 2, 172 * k, 28 * k, sw - 30 * k, Color{200, 235, 255, 255}, 1);
  const std::vector<int> cards = this->cards();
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
        {0.05f, 0.08f, 0.2f, 0.32f, 0.45f, 0.6f, 0.78f, 0.95f},
        {0.3f, 0.7f, 0.2f, 0.5f, 0.9f, 0.35f, 0.6f, 0.25f},
        {0.1f, 0.45f, 0.3f, 0.7f, 0.4f, 0.85f, 0.5f, 0.2f}};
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
  Profile& p = profile();
  WorkoutSpec& w = spec();

  std::string blurb = blurbs[mode_];
  if (mode_ == kTourCard) {
    blurb += "  \xC2\xB7  about " + std::to_string(int(std::lround(tourMinutes()))) + " min";
  } else if (mode_ == kTodayCard) {
    blurb = todayText() + "  \xC2\xB7  " + blurb;
  } else if (mode_ == kClassicCard) {
    if (const Route* r = findRoute(w.route)) blurb = r->name + "  \xC2\xB7  " + routeSize(*r);
  } else if (mode_ == kRampCard) {
    // It ends when the rider does: say how long that should be at their FTP.
    blurb += "  \xC2\xB7  about " + std::to_string(int(std::lround(rampExpectedMinutes(w)))) + " min";
  } else if (mode_ == 2 || mode_ > kClassicCard) {  // no length setting: say what the settings add up to
    WorkoutStream plan(w);
    blurb += "  \xC2\xB7  about " + std::to_string(int(std::lround(plan.plannedMinutes()))) + " min";
  }
  float bw = hud_.measure(blurb, 30 * k) + 60 * k;
  hud_.panel({W / 2 - bw / 2, y0 + ch + 16 * k, bw, 54 * k}, {38, 44, 56, 170});
  hud_.text(blurb, W / 2, y0 + ch + 24 * k, 30 * k, WHITE, 1);

  std::vector<Opt> opts = options(w);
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
    if (on) step(o, (in.pressed(Action::Right) ? o.step : 0) - (in.pressed(Action::Left) ? o.step : 0));
    hud_.text(o.label, x + 24 * k, y + 13 * k, 28 * k, kSoft);
    hud_.text("<  " + valueText(o) + "  >", x + rw - 24 * k, y + 9 * k, 34 * k, kInk, -1);
  }
  settle(w);

  hint("Left/Right: choose   Up/Down: settings   A: start (on Scenery: pick a place)   B: who's riding   In the ride: LB/RB shift, Menu pauses");
  if (in.pressed(Action::Back) || std::exchange(leave_, false)) {
    profiles_.save();
    MenuResult r;
    r.back = true;
    return r;
  }
  // A on the Scenery row opens the scenery screen instead of starting.
  if (in.pressed(Action::Accept) && !startNow && cursor_ == sceneryRow(opts) + 1) {
    bar_ = Bar::Scenery;
    return {};
  }
  if (in.pressed(Action::Accept) || startNow) {
    if (!w.sameRoute || w.seed <= 1) w.seed = unsigned(2 + std::rand() % (1 << 30));
    p.lastCard = mode_;
    profiles_.save();
    bar_ = Bar::Cards;
    MenuResult r;
    r.start = true;
    r.card = mode_;
    r.spec = w;
    return r;
  }
  return {};
}

WorkoutSpec& RideMenu::spec() {
  // Every setting for the chosen card, kept on the profile so each rider
  // finds the ride as they left it.
  Profile& p = profile();
  WorkoutSpec& w = p.rides[size_t(mode_)];
  if (mode_ == kTodayCard) {
    // The date's, whoever rides; only how the hills feel is the rider's.
    const bool kids = std::any_of(profiles_.list.begin(), profiles_.list.end(), [](const Profile& q) { return q.young(); });
    const int difficulty = w.difficulty;
    w = todaySpec(localDay(long(std::time(nullptr))), kids);
    w.difficulty = difficulty;
    if (p.young()) w.feel = 1;
    return w;
  }
  w.mode = cardMode(mode_);
  if (mode_ == kClassicCard && !routes().empty()) {
    // The route picked (a gentle one until a young rider has), on its own bike, its country after the finish.
    const Route* r = findRoute(w.route);
    if (!r) r = &routes()[size_t(routeOrder(p.young()).front())];
    w.route = r->id;
    w.bike = r->bike == Bike::Mtb ? 1 : 0;
    w.scenery = int(r->biome()) + 1;
  }
  w.ftp = p.ftp;
  w.mass = p.mass();
  return w;
}

std::vector<RideMenu::Opt> RideMenu::options(WorkoutSpec& w) {
  const bool young = profile().young();
  static const char* const kRoute[] = {"New", "Same as last"};
  sameRoute_ = w.sameRoute ? 1 : 0;
  auto num = [](const char* l, int* v, float lo, float hi, float st, const char* u) { return Opt{l, nullptr, v, lo, hi, st, u}; };
  auto real = [](const char* l, float* v, float lo, float hi, float st, const char* u) { return Opt{l, v, nullptr, lo, hi, st, u}; };
  std::vector<Opt> opts;
  if (oneButton()) {  // nothing to set
    control_ = 0;
    return opts;
  }
  if (young) {
    // Fewer, simpler settings, and shorter rides.
    if (mode_ < kClassicCard) opts.push_back(num("Length", &w.minutes, 10, 90, 5, "min"));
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
  static std::vector<const char*> kScenery;  // "Mixed", every biome by its name, then the real places
  if (kScenery.empty())
    for (int i = 0; i < sceneryChoices(); i++) kScenery.push_back(sceneryName(i));
  if (mode_ == kClassicCard) {
    static std::vector<const char*> kRouteNames;
    if (kRouteNames.empty())
      for (const Route& r : routes()) kRouteNames.push_back(r.name.c_str());
    routeAt_ = routeIndex(w.route);
    if (!kRouteNames.empty()) opts.push_back({"Which route", nullptr, &routeAt_, 0, float(kRouteNames.size()) - 1, 1, "", kRouteNames.data()});
  } else {
    opts.push_back({"Bike", nullptr, &w.bike, 0, 1, 1, "", kBikes});
    opts.push_back({"Scenery", nullptr, &w.scenery, 0, float(sceneryChoices() - 1), 1, "", kScenery.data()});
  }
  // The weather (weather.h): as it comes (each stage's to suit its place), or one for every stage where the place has it.
  static const char* kWeather[kWeatherSettings] = {};
  for (int i = 0; i < kWeatherSettings; i++) kWeather[i] = weatherSettingName(i);
  opts.push_back({"Weather", nullptr, &w.weather, 0, float(kWeatherSettings - 1), 1, "", kWeather});
  // Things to ride over on a trail (obstacle.h): only where the ride has
  // no target powers to hold. Riders under 14 get the gentle ones at most.
  static const char* const kObstacles[] = {"None", "Gentle", "Full"};
  if (young) w.obstacles = std::min(w.obstacles, 1);
  if (w.bike == 1 && !hasTargets(cardMode(mode_)))
    opts.push_back({"Obstacles", nullptr, &w.obstacles, 0, young ? 1.0f : 2.0f, 1, "", kObstacles});
  // Feel the trail (feel.h): mud and sand drag, packed dirt runs free. Not
  // at a fixed resistance, which nothing on the trail changes.
  static const char* const kFeel[] = {"Off", "Gentle", "Full"};
  if (young) w.feel = std::min(w.feel, 1);
  if (w.bike == 1 && !hasTargets(cardMode(mode_)) && w.control != 2)
    opts.push_back({"Trail feel", nullptr, &w.feel, 0, young ? 1.0f : 2.0f, 1, "", kFeel});
  // How the trainer is used (control.h): hills for everyone; ERG where the
  // ride has target powers; a fixed resistance on any adult ride.
  static const char* const kControlAll[] = {"Hills", "ERG: holds the power", "Fixed resistance"};
  static const char* const kControlNoErg[] = {"Hills", "Fixed resistance"};
  const bool ergHere = hasTargets(cardMode(mode_));
  if (young) w.control = 0;
  if (!ergHere && w.control == 1) w.control = 0;
  control_ = ergHere ? w.control : (w.control == 2 ? 1 : 0);
  if (!young) opts.push_back({"Trainer", nullptr, &control_, 0, ergHere ? 2.0f : 1.0f, 1, "", ergHere ? kControlAll : kControlNoErg});
  if (w.control == 2) opts.push_back(num("Resistance", &w.resistance, 0, 100, 5, "%"));
  // Difficulty scales the hills, which only hills mode sends to the trainer.
  if (w.control == 0) opts.push_back(num("Difficulty", &w.difficulty, 0, 150, 10, "%"));
  // Intensity scales a session's efforts, whichever way the trainer is used;
  // "too easy" and "too hard" after the ride step it.
  if (hasIntensity(cardMode(mode_))) opts.push_back(num("Intensity", &w.intensity, kMinIntensity, kMaxIntensity, 5, "%"));
  if (mode_ != kClassicCard) opts.push_back({"Route", nullptr, &sameRoute_, 0, 1, 1, "", kRoute});

  return opts;
}

std::vector<int> RideMenu::barRows(const std::vector<Opt>& opts) {
  std::vector<int> rows;
  for (int i = 0; i < int(opts.size()); i++)
    if (i != sceneryRow(opts)) rows.push_back(i);
  return rows;
}

int RideMenu::sceneryRow(const std::vector<Opt>& opts) {
  for (int i = 0; i < int(opts.size()); i++)
    if (const std::string l = opts[size_t(i)].label; l == "Scenery" || l == "Which route") return i;
  return -1;
}

// Every place to ride as a tile: the one picked lit, with a strip of its
// colours. The bridge's scenery cards move the highlight here, and a
// gamepad can pick too.
MenuResult RideMenu::sceneryScreen(const Input& in) {
  float k = K(), W = float(GetScreenWidth());
  WorkoutSpec& w = spec();
  title("Where to ride?", "");
  std::string sub = std::string(names[mode_]) + "  \xC2\xB7  " + sceneryName(w.scenery);
  float sw = hud_.measure(sub, 28 * k) + 50 * k;
  hud_.panel({W / 2 - sw / 2, 164 * k, sw, 46 * k}, {38, 44, 56, 170});
  hud_.text(sub, W / 2, 172 * k, 28 * k, Color{200, 235, 255, 255}, 1);

  const int n = sceneryChoices(), cols = 4;
  int s = std::clamp(w.scenery, 0, n - 1);
  if (in.pressed(Action::Right)) s = std::min(n - 1, s + 1);
  if (in.pressed(Action::Left)) s = std::max(0, s - 1);
  if (in.pressed(Action::Down) && s + cols < n) s += cols;
  if (in.pressed(Action::Up) && s - cols >= 0) s -= cols;
  pickScenery(w, s);
  if (const Route* r = sceneryRoute(s); r && !r->credit.empty()) hud_.textOnScene(r->credit, W / 2, 213 * k, 20 * k, WHITE, 1);

  // (Five rows once there are more than 16 places: the tiles shorten to fit the screen.)
  const int rows = (n + cols - 1) / cols;
  const float tw = 400 * k, gap = (rows > 4 ? 18 : 24) * k, x0 = W / 2 - (cols * tw + (cols - 1) * gap) / 2, y0 = 240 * k;
  const float th = std::min(150 * k, (float(GetScreenHeight()) - y0 - 60 * k - float(rows - 1) * gap) / float(rows));
  for (int i = 0; i < n; i++) {
    Rectangle r{x0 + float(i % cols) * (tw + gap), y0 + float(i / cols) * (th + gap), tw, th};
    bool on = i == s;
    hud_.panel(r, on ? kCardOn : kCard);
    if (on) DrawRectangleRoundedLinesEx(r, 0.2f, 8, 5 * k, kAccent);
    hud_.textFit(sceneryName(i), r.x + tw / 2, r.y + 18 * k, 34 * k, tw - 30 * k, on ? kInk : kSoft, 1);
    hud_.textFit(sceneryBlurb(i), r.x + tw / 2, r.y + 62 * k, 24 * k, tw - 30 * k, kSoft, 1);
    // A strip of the place's colours: Mixed gets a little of everywhere.
    const bool small = th < 140 * k;
    const float sx = r.x + 30 * k, sy = r.y + th - (small ? 24 : 40) * k, sl = tw - 60 * k, sh = (small ? 12 : 16) * k;
    if (i == 0) {
      for (int b = 0; b < kRideBiomes; b++)
        DrawRectangleRec({sx + sl * float(b) / kRideBiomes, sy, sl / kRideBiomes + 1, sh}, biome(BiomeId(b)).grassA);
    } else {
      const Biome& b = biome(sceneryRoute(i) ? sceneryRoute(i)->biome() : BiomeId(i - 1));
      const Color strip[4] = {b.grassA, b.verge, b.rockA, b.strata[1]};
      for (int j = 0; j < 4; j++) DrawRectangleRec({sx + sl * float(j) / 4, sy, sl / 4 + 1, sh}, strip[j]);
    }
  }
  hint("Arrows: choose   A: ride here   B: back to the rides");
  if (in.pressed(Action::Accept)) {
    bar_ = Bar::Settings;
    cursor_ = sceneryRow(options(w)) + 1;
  } else if (in.pressed(Action::Back)) {
    bar_ = Bar::Cards;
    cursor_ = 0;
  }
  return {};
}

// The named routes, each with its climbs drawn, what's on it, and how long it is.
MenuResult RideMenu::routeScreen(const Input& in) {
  const float k = K(), W = float(GetScreenWidth());
  WorkoutSpec& w = spec();
  const std::vector<int> order = routeOrder(profile().young());
  const int n = int(order.size()), cols = 3, rows = (n + cols - 1) / cols;
  title("Which route?", "");
  if (n > 0) {
    int s = int(std::find(order.begin(), order.end(), routeIndex(w.route)) - order.begin());
    if (in.pressed(Action::Right)) s = std::min(n - 1, s + 1);
    if (in.pressed(Action::Left)) s = std::max(0, s - 1);
    if (in.pressed(Action::Down) && s + cols < n) s += cols;
    if (in.pressed(Action::Up) && s - cols >= 0) s -= cols;
    const Route& picked = routes()[size_t(order[size_t(s)])];
    w.route = picked.id;
    const float bw = std::min(W - 60 * k, hud_.measure(picked.blurb, 28 * k) + 50 * k);
    hud_.panel({W / 2 - bw / 2, 164 * k, bw, 46 * k}, {38, 44, 56, 170});
    hud_.textFit(picked.blurb, W / 2, 172 * k, 28 * k, bw - 30 * k, Color{200, 235, 255, 255}, 1);
    // (A real place's data must be credited wherever it is offered.)
    if (!picked.credit.empty()) hud_.textOnScene(picked.credit, W / 2, 213 * k, 20 * k, WHITE, 1);
    const float tw = 560 * k, gap = 24 * k, x0 = W / 2 - (cols * tw + (cols - 1) * gap) / 2, y0 = 240 * k;
    const float th = std::min(180 * k, (float(GetScreenHeight()) - y0 - 90 * k - float(rows - 1) * gap) / float(rows));
    static std::vector<std::vector<float>> sketches;  // (the routes don't change)
    if (sketches.empty())
      for (const Route& r : routes()) sketches.push_back(r.sketch(25));
    for (int i = 0; i < n; i++) {
      const Route& r = routes()[size_t(order[size_t(i)])];
      const Rectangle c{x0 + float(i % cols) * (tw + gap), y0 + float(i / cols) * (th + gap), tw, th};
      const bool on = i == s;
      hud_.panel(c, on ? kCardOn : kCard);
      if (on) DrawRectangleRoundedLinesEx(c, 0.2f, 8, 5 * k, kAccent);
      hud_.textFit(r.name, c.x + tw / 2, c.y + 12 * k, 34 * k, tw - 30 * k, on ? kInk : kSoft, 1);
      hud_.textFit(std::string(biome(r.biome()).name) + "  \xC2\xB7  " + routeSize(r) + (r.gentle ? "  \xC2\xB7  gentle" : ""),
                   c.x + tw / 2, c.y + 50 * k, 24 * k, tw - 30 * k, kSoft, 1);
      const std::vector<float>& h = sketches[size_t(order[size_t(i)])];
      const float pad = 30 * k, dx = (tw - 2 * pad) / float(h.size() - 1), base = c.y + th - 12 * k, tall = th - 100 * k;
      const float metres = r.length() / float(h.size() - 1);
      for (size_t j = 0; j + 1 < h.size(); j++) {
        const float xa = c.x + pad + float(j) * dx, xb = xa + dx, ya = base - (4 * k + h[j] * tall), yb = base - (4 * k + h[j + 1] * tall);
        const Color col = Hud::gradeColour((h[j + 1] - h[j]) * std::max(60.0f, r.gain()) / metres * 100);
        DrawTriangle({xa, ya}, {xa, base}, {xb, base}, col);
        DrawTriangle({xa, ya}, {xb, base}, {xb, yb}, col);
      }
    }
  }
  hint("Arrows: choose   A: ride this one   B: back to the rides");
  if (in.pressed(Action::Accept)) {
    bar_ = Bar::Settings;
    cursor_ = sceneryRow(options(w)) + 1;
  } else if (in.pressed(Action::Back)) {
    bar_ = Bar::Cards;
    cursor_ = 0;
  }
  return {};
}

bool RideMenu::oneButton() const { return mode_ == kTourCard || mode_ == kTodayCard; }

std::string RideMenu::todayText() const {
  const WorkoutSpec& w = profiles_.list[size_t(profiles_.last)].rides[size_t(kTodayCard)];  // (as spec() last set it)
  return std::string(sceneryName(w.scenery)) + "  \xC2\xB7  " + std::to_string(w.minutes) + " min";
}

std::string RideMenu::rideTitle() const {
  if (mode_ == kClassicCard)
    if (const Route* r = findRoute(profiles_.list[size_t(profiles_.last)].rides[size_t(kClassicCard)].route)) return r->name;
  return names[mode_];
}

void RideMenu::settle(WorkoutSpec& w) {
  const bool young = profile().young(), ergHere = hasTargets(cardMode(mode_));
  w.sameRoute = sameRoute_ == 1;
  if (mode_ == kClassicCard && routeAt_ >= 0 && routeAt_ < int(routes().size())) w.route = routes()[size_t(routeAt_)].id;
  if (!young) w.control = ergHere ? control_ : (control_ == 1 ? 2 : 0);
  if (young) w.minutes = std::min(w.minutes, 90);
  // Keep a range a range.
  if (mode_ == 0 && w.maxGrade < w.minGrade + 1) w.maxGrade = std::min(15.0f, w.minGrade + 1), w.minGrade = std::min(w.minGrade, w.maxGrade - 1);
  if (mode_ == 3 && w.maxGrade < w.minGrade + 2) w.maxGrade = w.minGrade + 2;
}

void RideMenu::step(Opt& o, float dv) {
  if (dv == 0) return;
  float v = std::clamp((o.f ? *o.f : float(*o.i)) + dv, o.lo, o.hi);
  if (o.f) *o.f = v;
  else *o.i = int(std::lround(v));
}

std::string RideMenu::valueText(const Opt& o) {
  const float v = o.f ? *o.f : float(*o.i);
  char val[48];
  if (o.names) std::snprintf(val, sizeof val, "%s", o.names[int(v)]);
  else if (o.f && std::fmod(o.step, 1.0f) != 0) std::snprintf(val, sizeof val, "%.1f%s%s", v, *o.unit == '%' ? "" : " ", o.unit);
  else std::snprintf(val, sizeof val, "%d%s%s", int(std::lround(v)), *o.unit == '%' || !*o.unit ? "" : " ", o.unit);
  return val;
}

// A touch on the handlebars' menu. The TV follows: the card on show, the
// setting being changed.
bool RideMenu::touch(const MenuEvent& e) {
  const std::vector<int> cs = cards();
  switch (bar_) {
    case Bar::Cards:
      if (e.kind == MenuEvent::Back) leave_ = true;
      if ((e.kind == MenuEvent::Focus || e.kind == MenuEvent::Choose) && e.value >= 0 && e.value < int(cs.size())) {
        mode_ = cs[size_t(e.value)];
        cursor_ = 0;
        if (e.kind == MenuEvent::Choose) bar_ = oneButton() ? Bar::Settings : Bar::Scenery;
      }
      return false;
    case Bar::Scenery: {
      WorkoutSpec& w = spec();
      if (e.kind == MenuEvent::Back) {
        bar_ = Bar::Cards, cursor_ = 0;
      } else if (mode_ == kClassicCard) {
        const std::vector<int> order = routeOrder(profile().young());
        if ((e.kind == MenuEvent::Focus || e.kind == MenuEvent::Choose) && e.value >= 0 && e.value < int(order.size())) {
          w.route = routes()[size_t(order[size_t(e.value)])].id;
          if (e.kind == MenuEvent::Choose) bar_ = Bar::Settings, cursor_ = 1;
        }
      } else if ((e.kind == MenuEvent::Focus || e.kind == MenuEvent::Choose) && e.value >= 0 &&
                 e.value + sceneryWindow(w.scenery) < sceneryChoices()) {
        pickScenery(w, e.value + sceneryWindow(w.scenery));
        if (e.kind == MenuEvent::Choose) bar_ = Bar::Settings, cursor_ = 1;
      }
      return false;
    }
    case Bar::Settings: {
      WorkoutSpec& w = spec();
      const std::vector<int> rows = barRows(options(w));
      if (e.kind == MenuEvent::Back) bar_ = oneButton() ? Bar::Cards : Bar::Scenery, cursor_ = 0;
      else if (e.kind == MenuEvent::Act) return true;
      else if (e.kind == MenuEvent::Choose && e.value >= 0 && e.value < int(rows.size()))
        bar_ = Bar::Value, barRow_ = rows[size_t(e.value)], cursor_ = barRow_ + 1;
      return false;
    }
    case Bar::Value: {
      WorkoutSpec& w = spec();
      std::vector<Opt> opts = options(w);
      if (barRow_ >= int(opts.size()) || e.kind == MenuEvent::Back || e.kind == MenuEvent::Act) {
        bar_ = Bar::Settings;
        return false;
      }
      Opt& o = opts[size_t(barRow_)];
      if (e.kind == MenuEvent::Less) step(o, -o.step);
      if (e.kind == MenuEvent::More) step(o, o.step);
      settle(w);
      return false;
    }
  }
  return false;
}

GameMenu RideMenu::handlebar() {
  GameMenu m;
  const std::vector<int> cs = cards();
  WorkoutSpec& w = spec();
  std::vector<Opt> opts = options(w);
  if (bar_ == Bar::Value && barRow_ >= int(opts.size())) bar_ = Bar::Settings;
  m.key = bar_ == Bar::Cards ? 0 : int(bar_) * 10000 + mode_ * 100 + (bar_ == Bar::Value ? barRow_ : bar_ == Bar::Scenery ? sceneryWindow(spec().scenery) : 0);
  switch (bar_) {
    case Bar::Cards:
      m.layout = GameMenu::Cards;
      m.title = "What's the ride?";
      m.back = true;
      for (int c : cs) m.items.push_back({names[c], c == suggest_.card ? "Suggested today" : shortBlurbs[c]});
      m.selected = int(std::find(cs.begin(), cs.end(), mode_) - cs.begin());
      if (m.selected == int(cs.size())) m.selected = 0;
      break;
    case Bar::Scenery:
      m.layout = GameMenu::Cards;
      m.title = "Where to ride?";
      m.action = "Ride here";
      m.back = true;
      if (mode_ == kClassicCard) {
        m.title = "Which route?";
        for (int i : routeOrder(profile().young())) {
          const Route& r = routes()[size_t(i)];
          if (r.id == w.route) m.selected = int(m.items.size());
          m.items.push_back({r.name, routeSize(r)});
        }
      } else {
        // The bridge takes at most 16 cards (a new menu id when the window
        // moves, so the bridge starts again at the selected card).
        const int off = sceneryWindow(w.scenery);
        for (int i = off; i < sceneryChoices() && m.items.size() < 16; i++) m.items.push_back({sceneryName(i), sceneryBlurb(i)});
        m.selected = std::clamp(w.scenery - off, 0, int(m.items.size()) - 1);
      }
      break;
    case Bar::Settings: {
      m.layout = GameMenu::List;
      m.title = rideTitle();
      m.action = "Start";
      m.back = true;
      const std::vector<int> rows = barRows(opts);
      for (size_t r = 0; r < rows.size() && m.items.size() < 16; r++) {
        const Opt& o = opts[size_t(rows[r])];
        m.items.push_back({o.label, valueText(o)});
        if (cursor_ == rows[r] + 1) m.selected = int(r);
      }
      if (mode_ == kTourCard) m.items.push_back({"Every place, timed", "about " + std::to_string(int(std::lround(tourMinutes()))) + " min"});
      if (mode_ == kTodayCard) m.items.push_back({sceneryName(w.scenery), std::to_string(w.minutes) + " min"});
      break;
    }
    case Bar::Value: {
      const Opt& o = opts[size_t(barRow_)];
      m.layout = GameMenu::Value;
      m.title = o.label;
      m.action = "Done";
      m.back = true;
      // The big value, and its unit under it (words stand alone).
      std::string v = valueText(o), unit = o.names ? "" : o.unit;
      if (!unit.empty() && v.size() > unit.size() && v.compare(v.size() - unit.size(), unit.size(), unit) == 0)
        v = v.substr(0, v.size() - unit.size()), v.erase(v.find_last_not_of(' ') + 1);
      m.items.push_back({v, unit});
      m.selected = 0;
      break;
    }
  }
  return m;
}

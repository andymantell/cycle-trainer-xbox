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
#include "units.h"

namespace {
float K() { return GetScreenHeight() / 1080.0f; }
// The list of rides down the left, and where a ride's own page starts.
constexpr float kListW = 560, kPageX = 700;
// A little hill sketch for each ride (0..1, evenly spaced along it).
const float kShapes[kRideCards][8] = {
    {0, 0.05f, 0.2f, 0.45f, 0.7f, 0.95f, 0.6f, 0.3f},     {0.2f, 0.5f, 0.3f, 0.6f, 0.35f, 0.55f, 0.25f, 0.45f},
    {0.1f, 0.15f, 0.6f, 0.3f, 0.75f, 0.45f, 0.9f, 0.4f},  {0.3f, 0.6f, 0.2f, 0.8f, 0.5f, 0.4f, 0.7f, 0.2f},
    {0, 0.08f, 0.25f, 0.4f, 0.6f, 0.8f, 0.95f, 1.0f},     {0.1f, 0.4f, 0.3f, 0.6f, 0.5f, 0.8f, 0.7f, 0.6f},
    {0.1f, 0.6f, 0.4f, 0.75f, 0.6f, 0.8f, 0.72f, 0.78f},  {0.2f, 0.35f, 0.6f, 0.7f, 0.95f, 0.6f, 0.4f, 0.3f},
    {0.3f, 0.6f, 0.3f, 0.6f, 0.3f, 0.6f, 0.3f, 0.6f},     {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
    {0.3f, 0.3f, 0.32f, 0.3f, 0.3f, 0.32f, 0.3f, 0.3f},   {0.2f, 0.26f, 0.3f, 0.27f, 0.33f, 0.38f, 0.34f, 0.3f},
    {0.2f, 0.21f, 0.2f, 0.22f, 0.21f, 0.2f, 0.21f, 0.2f}, {0.05f, 0.08f, 0.2f, 0.32f, 0.45f, 0.6f, 0.78f, 0.95f},
    {0.3f, 0.7f, 0.2f, 0.5f, 0.9f, 0.35f, 0.6f, 0.25f},   {0.1f, 0.45f, 0.3f, 0.7f, 0.4f, 0.85f, 0.5f, 0.2f}};
// The sketch as heights for Hud::hills: rounded between its points.
std::vector<float> sketchHeights(const float (&shape)[8], float metres) {
  std::vector<float> h;
  for (int i = 0; i < 7; i++)
    for (int j = 0; j < (i == 6 ? 17 : 16); j++) {
      const float t = float(j) / 16, e = t * t * (3 - 2 * t);
      h.push_back((shape[i] + (shape[i + 1] - shape[i]) * e) * metres);
    }
  return h;
}
// The rides in the order they're listed, and which start a group.
const char* groupOf(int card) {
  if (card == kTodayCard) return "Just ride";
  if (card == 2) return "Train";
  if (card == kRampCard) return "More";
  return nullptr;
}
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
  if (const Route* r = sceneryRoute(s)) return r->stages.front().surveyed() ? "A real trail, mapped" : "An invented valley: choose your way at the junctions";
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
// "Trail, 3.7 mi, 210 m up": fits the bridge's cards.
std::string routeSize(const Route& r) {
  char b[64];
  std::snprintf(b, sizeof b, "%s, %s, %d m up", r.bike == Bike::Mtb ? "Trail" : "Road", milesText(r.length()).c_str(),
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

std::vector<int> RideMenu::cards() const {
  // Young riders get the free-form rides, not the structured ones.
  if (profiles_.list[size_t(profiles_.last)].young()) return {kTodayCard, 1, 3, kClassicCard};
  return {kTodayCard, 0, 1, 3, kClassicCard, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, kTourCard};  // (16: all the bridge takes)
}

void RideMenu::openScenery(bool routes) {
  mode_ = routes ? kClassicCard : 1;
  cursor_ = 0;
  bar_ = Bar::Scenery;
}

MenuResult RideMenu::frame(const Input& in, const std::vector<MenuEvent>& touches) {
  bool startNow = false;
  for (const MenuEvent& e : touches) startNow = touch(e) || startNow;
  if (bar_ == Bar::Scenery && !startNow) return mode_ == kClassicCard ? routeScreen(in) : sceneryScreen(in);
  const float k = K(), W = float(GetScreenWidth()), H = float(GetScreenHeight());
  if (in.pressed(Action::Camera)) takeSuggestion(), cursor_ = 0;
  const std::vector<int> cards = this->cards();
  const int nc = int(cards.size());
  int at = int(std::find(cards.begin(), cards.end(), mode_) - cards.begin());
  if (at == nc) at = 0;
  if (cursor_ == 0) {
    if (in.pressed(Action::Down)) at = (at + 1) % nc;
    if (in.pressed(Action::Up)) at = (at + nc - 1) % nc;
  }
  mode_ = cards[size_t(at)];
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
  std::vector<Opt> opts = options(w);
  const int n = int(opts.size());  // (the cursor: 0 the list of rides, 1..n the settings, n + 1 Start)
  if (cursor_ == 0) {
    if (in.pressed(Action::Right)) cursor_ = 1;
  } else {
    if (cursor_ <= n) {
      Opt& o = opts[size_t(cursor_ - 1)];
      step(o, (in.pressed(Action::Right) ? o.step : 0) - (in.pressed(Action::Left) ? o.step : 0));
    } else if (in.pressed(Action::Left)) {
      cursor_ = 0;
    }
    if (cursor_ > 0 && in.pressed(Action::Down)) cursor_ = std::min(n + 1, cursor_ + 1);
    if (cursor_ > 0 && in.pressed(Action::Up)) cursor_ = std::max(1, cursor_ - 1);
  }

  // The rides, down the left on their own dark ground, in their groups.
  hud_.titleBand();
  DrawRectangleRec({0, 0, kListW * k, H}, {20, 33, 27, 237});
  {
    const bool grouped = nc > 5;
    const float rh = (grouped ? 47 : 64) * k, size = (grouped ? 32 : 38) * k;
    float y = (grouped ? 40 : 120) * k;
    if (!grouped) hud_.text("What's the ride?", kMargin * k, 48 * k, 38 * k, kSun);
    for (int i = 0; i < nc; i++) {
      const char* group = grouped ? groupOf(cards[size_t(i)]) : nullptr;
      if (group) {
        if (i > 0) y += 14 * k;
        hud_.text(group, kMargin * k, y + 2 * k, 28 * k, kSun);
        y += 40 * k;
      }
      const bool on = i == at;
      if (on) {
        // A fingerpost, pointing at the ride's page.
        const float top = y - 6 * k, tall = rh + 8 * k, end = kListW * k + (cursor_ == 0 ? 12 : -40) * k, tip = 40 * k;
        const Color c = cursor_ == 0 ? kChalk : Color{211, 214, 200, 235};
        DrawRectangleRec({0, top, end, tall}, c);
        DrawTriangle({end, top}, {end, top + tall}, {end + tip, top + tall / 2}, c);
      }
      hud_.textFit(names[cards[size_t(i)]], kMargin * k, y + (rh - size) / 2 - 2 * k, on ? size * 1.12f : size, (kListW - kMargin - 40) * k, on ? kNight : kChalk);
      y += rh;
    }
    std::string who = profile().name;
    if (!profile().young()) who += ", FTP " + std::to_string(int(std::lround(profile().ftp))) + " W";
    hud_.textFit(who, kMargin * k, 1014 * k, 30 * k, (kListW - kMargin - 30) * k, kDim);
  }

  // The day's suggestion, top right.
  {
    const bool can = suggest_.card >= 0;
    const std::string s = can ? "Suggested today: " + suggest_.what : suggest_.why == "you've ridden today" ? "Ridden today: well done" : "A good day for a rest";
    const float R = W - kMargin * k, sw = hud_.measure(s, 32 * k);
    hud_.textOnScene(s, R, 48 * k, 32 * k, kChalk, -1);
    if (can) hud_.button("Y", R - sw - 58 * k, 49 * k, 30 * k);
    if (can || suggest_.why != "you've ridden today") hud_.textOnScene(suggest_.why, R, 94 * k, 28 * k, kDim, -1);
  }

  // The ride's page, up from the bottom: its name, what it is, its hills,
  // its settings in two columns, and Start.
  const int rows = (n + 1) / 2;
  const float rh = (rows > 5 ? 50 : 58) * k, X = kPageX * k, pw = W - kMargin * k - X, startY = 902 * k;
  const float gridY = startY - 24 * k - float(rows) * rh, hillsY = gridY - 140 * k, nameY = hillsY - 160 * k;
  {
    const Color dark{12, 20, 16, 240}, mid{12, 20, 16, 224}, clear{12, 20, 16, 0};
    const float x0 = kListW * k, y0 = nameY - 130 * k, y1 = hillsY;
    DrawQuadGradient({x0, y0}, {W, y0}, {W, y1}, {x0, y1}, clear, clear, mid, mid);
    DrawQuadGradient({x0, y1}, {W, y1}, {W, H}, {x0, H}, mid, mid, dark, dark);
  }
  hud_.textFit(rideTitle(), X, nameY, 92 * k, pw, kChalk);
  hud_.textFit(blurb, X, nameY + 106 * k, 34 * k, pw, kDim);
  hud_.hills(sketchHeights(kShapes[mode_], 150), 5000, {X, hillsY, pw, 116 * k}, 3 * k);
  const float cw = (pw - 48 * k) / 2;
  for (int i = 0; i < n; i++) {
    const Opt& o = opts[size_t(i)];
    const Rectangle r{X + float(i / rows) * (cw + 48 * k), gridY + float(i % rows) * rh, cw, rh};
    const bool on = cursor_ == i + 1;
    if (on) hud_.row({r.x - 14 * k, r.y, r.width + 28 * k, r.height}, true);
    else DrawRectangleRec({r.x, r.y + r.height - 2 * k, r.width, 2 * k}, {245, 241, 230, 77});
    const float ty = r.y + (rh - 32 * k) / 2, lw = hud_.measure(o.label, 32 * k);
    hud_.text(o.label, r.x, ty, 32 * k, Hud::rowInk(on, true));
    hud_.textFit(on ? "<  " + valueText(o) + "  >" : valueText(o), r.x + r.width, ty, 32 * k, r.width - lw - 24 * k, Hud::rowInk(on), -1);
  }
  {
    const bool on = cursor_ == n + 1;
    const Rectangle b{X, startY, pw, 72 * k};
    if (on) DrawRectangleRec({b.x - 8 * k, b.y - 8 * k, b.width + 16 * k, b.height + 16 * k}, kChalk);
    DrawRectangleRec(b, kSun);
    hud_.text("Start riding", b.x + b.width / 2, b.y + 15 * k, 42 * k, kNight, 1);
  }
  settle(w);

  const bool place = cursor_ == sceneryRow(opts) + 1 && cursor_ > 0;
  hud_.hints(cursor_ == 0 ? n == 0 ? "A: start   B: who's riding" : "A: start   B: who's riding   Right: settings" : place ? "A: see them all   B: the rides   Left/Right: change"
                                                                                        : "A: start   B: the rides   Left/Right: change",
             kPageX * k);
  // B: out of the settings first, then back to who's riding.
  if (in.pressed(Action::Back) && cursor_ > 0) {
    cursor_ = 0;
    return {};
  }
  if (in.pressed(Action::Back) || std::exchange(leave_, false)) {
    profiles_.save();
    MenuResult r;
    r.back = true;
    return r;
  }
  // A on the Place row opens the place picker instead of starting. (Not on
  // the card's name where it has no such row: the tour, today's trail.)
  if (in.pressed(Action::Accept) && !startNow && place) {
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
    opts.push_back({"Place", nullptr, &w.scenery, 0, float(sceneryChoices() - 1), 1, "", kScenery.data()});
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
    if (const std::string l = opts[size_t(i)].label; l == "Place" || l == "Which route") return i;
  return -1;
}

// A real place's map and survey data must be credited wherever it is
// offered: beside the buttons' hints, at the foot of the page.
static void dataCredit(const Hud& hud, const Route& r) {
  const float k = K(), W = float(GetScreenWidth());
  if (!r.credit.empty()) hud.textFit(r.credit, W - kMargin * k, 1004 * k, 24 * k, W - (2 * kMargin + 480) * k, kDim, -1);
}

// Every place to ride as a photograph of it (assets/ui/places.jpg, made by
// tools/ui/place_sheet.py: a tile a place, in this order). The bridge's
// scenery cards move the highlight here, and a gamepad can pick too.
MenuResult RideMenu::sceneryScreen(const Input& in) {
  const float k = K(), W = float(GetScreenWidth()), H = float(GetScreenHeight());
  WorkoutSpec& w = spec();
  const int n = sceneryChoices(), cols = 6, rows = (n + cols - 1) / cols;
  int s = std::clamp(w.scenery, 0, n - 1);
  if (in.pressed(Action::Right)) s = std::min(n - 1, s + 1);
  if (in.pressed(Action::Left)) s = std::max(0, s - 1);
  if (in.pressed(Action::Down)) s = std::min(n - 1, s + cols);
  if (in.pressed(Action::Up) && s - cols >= 0) s -= cols;
  pickScenery(w, s);

  DrawRectangleRec({0, 0, W, H}, {20, 33, 27, 225});
  hud_.text("Where to?", kMargin * k, 48 * k, 64 * k, kChalk);
  hud_.text(sceneryBlurb(s), W - kMargin * k, 70 * k, 32 * k, kDim, -1);
  // (The sheet's own rows: its tiles are 10 by 7.)
  int sheetW = 0, sheetH = 0, sheetV = 0;
  ui2d::pictures(&sheetW, &sheetH, &sheetV);
  const int sheetRows = std::max(1, sheetW > 0 ? int(std::lround(float(sheetH) / (float(sheetW) / float(cols) * 0.7f))) : 1);
  // (As many rows as there are places for: the pictures shorten if there come to be more than three.)
  const float gapX = 18 * k, gapY = 22 * k, name = 56 * k, x0 = kMargin * k, y0 = 144 * k;
  const float tw = (W - 2 * x0 - float(cols - 1) * gapX) / float(cols), ph = std::min(tw * 0.7f, (980 * k - y0 + gapY) / float(rows) - name - gapY);
  for (int pass = 0; pass < 2; pass++)  // (the picked one last, over its neighbours)
    for (int i = 0; i < n; i++) {
      const bool on = i == s;
      if (on != (pass == 1)) continue;
      const Rectangle r{x0 + float(i % cols) * (tw + gapX), y0 + float(i / cols) * (ph + name + gapY), tw, ph};
      if (on) DrawRectangleRec({r.x - 9 * k, r.y - 9 * k, tw + 18 * k, ph + name + 12 * k}, kChalk);
      // (The middle of the picture where the tile is flatter than it.)
      const float cut = 1 - ph / (tw * 0.7f);
      if (i / cols < sheetRows)
        DrawPicture({float(i % cols) / float(cols), (float(i / cols) + cut / 2) / float(sheetRows), 1.0f / float(cols), (1 - cut) / float(sheetRows)}, r, WHITE);
      hud_.textFit(sceneryName(i), r.x + 2 * k, r.y + ph + 13 * k, 30 * k, tw - 4 * k, Hud::rowInk(on));
    }
  hud_.hints("A: ride here   B: the rides", kMargin * k);
  if (const Route* r = sceneryRoute(s)) dataCredit(hud_, *r);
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
  const float k = K(), W = float(GetScreenWidth()), H = float(GetScreenHeight());
  WorkoutSpec& w = spec();
  const std::vector<int> order = routeOrder(profile().young());
  const int n = int(order.size()), cols = 3, rows = (n + cols - 1) / cols;
  DrawRectangleRec({0, 0, W, H}, {20, 33, 27, 225});
  hud_.text("Which route?", kMargin * k, 48 * k, 64 * k, kChalk);
  if (n > 0) {
    int s = int(std::find(order.begin(), order.end(), routeIndex(w.route)) - order.begin());
    if (in.pressed(Action::Right)) s = std::min(n - 1, s + 1);
    if (in.pressed(Action::Left)) s = std::max(0, s - 1);
    if (in.pressed(Action::Down) && s + cols < n) s += cols;
    if (in.pressed(Action::Up) && s - cols >= 0) s -= cols;
    const Route& picked = routes()[size_t(order[size_t(s)])];
    w.route = picked.id;
    hud_.textFit(picked.blurb, W - kMargin * k, 70 * k, 32 * k, W - (2 * kMargin + 480) * k, kDim, -1);
    const float gap = 24 * k, x0 = kMargin * k, y0 = 150 * k, tw = (W - 2 * x0 - float(cols - 1) * gap) / float(cols);
    const float th = std::min(220 * k, (980 * k - y0 - float(rows - 1) * gap) / float(rows));
    dataCredit(hud_, picked);
    static std::vector<std::vector<float>> sketches;  // (the routes don't change)
    if (sketches.empty())
      for (const Route& r : routes()) {
        sketches.push_back(r.sketch(49));
        for (float& h : sketches.back()) h *= std::max(60.0f, r.gain());
      }
    for (int i = 0; i < n; i++) {
      const Route& r = routes()[size_t(order[size_t(i)])];
      const Rectangle c{x0 + float(i % cols) * (tw + gap), y0 + float(i / cols) * (th + gap), tw, th};
      const bool on = i == s;
      hud_.row(c, on);
      const float pad = 22 * k;
      hud_.textFit(r.name, c.x + pad, c.y + 14 * k, 34 * k, tw - 2 * pad, Hud::rowInk(on));
      hud_.textFit(std::string(biome(r.biome()).name) + ", " + routeSize(r) + (r.gentle ? ", gentle" : ""), c.x + pad, c.y + 54 * k, 28 * k, tw - 2 * pad,
                   Hud::rowInk(on, true));
      const Rectangle hr{c.x + pad, c.y + 92 * k, tw - 2 * pad, th - 104 * k};
      if (on) DrawRectangleRec({hr.x - 8 * k, hr.y - 4 * k, hr.width + 16 * k, hr.height + 8 * k}, kNight);
      if (hr.height > 12 * k) hud_.hills(sketches[size_t(order[size_t(i)])], r.length(), hr, 3 * k);
    }
  }
  hud_.hints("A: ride this one   B: the rides", kMargin * k);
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

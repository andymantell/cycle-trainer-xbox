#include "riders.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "companion.h"
#include "draw2d.h"
#include "ftp.h"
#include "hr_zones.h"
#include "rewards.h"
#include "ride_log.h"
#include "training.h"

namespace {
float K() { return GetScreenHeight() / 1080.0f; }
const Color kCard{255, 252, 245, 235}, kCardOn{255, 255, 255, 250}, kLit{31, 143, 214, 40};
const char* const kFieldNames[] = {"Name", "Age", "Weight", "Bike weight", "FTP", "Max heart rate", "Kit", "Rides a week", "Comes along", "Save", "Remove this rider"};
const char* const kLevelNames[] = {"Sound", "Volume", "Ambient", "Bike", "Game", "Done"};
const char* const kLevelAbout[] = {"", "", "Wind, water, birds and animals", "Tyres, chain, freewheel and gears",
                                   "Menus, countdowns and the summit fanfare", ""};
// The letters to spell a name with: 28 characters, then these.
const char kLetters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ-'";
constexpr int kChars = 28, kSpaceKey = 28, kDeleteKey = 29, kDoneKey = 30, kKeys = 31, kKeyCols = 7;
constexpr size_t kNameMax = 16;
// A first guess for a new rider under 14, to be set right by hand or by
// their rides (an FTP from riding only ever goes up: ftp.h).
constexpr float kYoungFtp = 100, kYoungKg = 40;
constexpr int kYoungDifficulty = 60;
std::string num(float v) {
  char b[16];
  std::snprintf(b, sizeof b, "%g", double(v));
  return b;
}
}  // namespace

void RidersScreen::open(const sfx::Mix& mix, long now) {
  mix_ = mix, now_ = now;
  at_ = At::List;
  cursor_ = profiles_.last;
  describe();
}

void RidersScreen::describe() {
  about_.clear();
  for (const Profile& p : profiles_.list) {
    const std::vector<RideSummary> rides = p.id.empty() ? std::vector<RideSummary>{} : loadRides(profiles_.ridesDir(p));
    const WeekSummary wk = recentWeeks(rides, p.ftp, now_, 1, p.weeklyGoal).back();
    std::string s;
    if (p.young()) {
      const int got = int(earned(progress(rides, p.weeklyGoal)).size());
      s = std::to_string(got) + (got == 1 ? " sticker" : " stickers");
    } else {
      s = "FTP " + std::to_string(int(std::lround(p.ftp))) + " W";
    }
    s += "  \xC2\xB7  ";
    if (p.weeklyGoal > 0) s += std::to_string(wk.rides) + " of " + std::to_string(p.weeklyGoal) + " rides this week";
    else s += std::to_string(wk.rides) + (wk.rides == 1 ? " ride" : " rides") + " this week";
    const int streak = weekStreak(rides, now_, p.weeklyGoal);
    if (streak > 1) s += "  \xC2\xB7  " + std::to_string(streak) + " weeks in a row";
    about_.push_back(s);
  }
}

std::string RidersScreen::extraText(int e) const {
  const std::string who = profiles_.list[size_t(profiles_.last)].name;
  switch (e) {
    case Add: return riders() < kMaxRiders ? "Add a rider" : "No room for more riders";
    case EditThis: return "Change " + who;
    case Rides: return who + "'s rides and bests";
    default: return "Sound";
  }
}

RidersScreen::Go RidersScreen::chooseRow(int row) {
  if (row < riders()) {
    profiles_.last = row;
    profiles_.save();
    return Go::Ride;
  }
  switch (row - riders()) {
    case Add:
      if (riders() < kMaxRiders) edit(-1);
      break;
    case EditThis: edit(profiles_.last); break;
    case Rides: return Go::History;
    case Sound: at_ = At::Sound, cursor_ = 0; break;
    default: break;
  }
  return Go::Stay;
}

void RidersScreen::edit(int which) {
  editing_ = which;
  estimate_ = 0;
  sureRemove_ = false;
  if (which < 0) {
    draft_ = Profile{};
    draft_.name = "Rider " + std::to_string(riders() + 1);
    draft_.jersey = riders() % kJerseyCount;
    draft_.lastCard = kTodayCard;  // somewhere to start with nothing to set
  } else {
    draft_ = profiles_.list[size_t(which)];
    if (!draft_.id.empty()) estimate_ = recentFtpEstimate(loadRides(profiles_.ridesDir(draft_)), now_);
  }
  at_ = At::Edit;
  cursor_ = 0;
}

void RidersScreen::chooseField(int f) {
  if (f != Remove) sureRemove_ = false;
  if (f == Name) {
    // A made-up name goes; a rider's own is there to be changed.
    name_ = draft_.name.rfind("Rider", 0) == 0 ? "" : draft_.name;
    letter_ = 0;
    at_ = At::Name;
  } else if (f == Save) {
    saveDraft();
  } else if (f == Remove) {
    if (!sureRemove_) {
      sureRemove_ = true;
      return;
    }
    // (Their rides stay on disk, in the folder of their id.)
    profiles_.list.erase(profiles_.list.begin() + editing_);
    profiles_.last = 0;
    profiles_.save();
    describe();
    at_ = At::List, cursor_ = 0;
  } else {
    at_ = At::Value;
  }
}

void RidersScreen::step(int f, int dir) {
  const bool wasYoung = draft_.young();
  switch (f) {
    case Age: draft_.age = std::clamp(draft_.age + dir, 0, 100); break;
    case Weight: draft_.riderKg = std::clamp(draft_.riderKg + float(dir), 15.0f, 200.0f); break;
    case BikeWeight: draft_.bikeKg = std::clamp(draft_.bikeKg + 0.5f * float(dir), 3.0f, 30.0f); break;
    case Ftp: draft_.ftp = std::clamp((std::round(draft_.ftp / 5) + float(dir)) * 5, 30.0f, 600.0f); break;
    case MaxHr: {
      // Automatic sits below the lowest; from it, up starts near the estimate.
      if (draft_.maxHr == 0) draft_.maxHr = dir > 0 ? maxHrOf(draft_).bpm : 0;
      else if ((draft_.maxHr += dir) < 120) draft_.maxHr = 0;
      draft_.maxHr = std::min(draft_.maxHr, 230);
      break;
    }
    case Kit: draft_.jersey = (draft_.jersey + dir + kJerseyCount) % kJerseyCount; break;
    case Goal: draft_.weeklyGoal = std::clamp(draft_.weeklyGoal + dir, 0, 7); break;
    case Friend: draft_.companion = (draft_.companion + dir + kCompanions) % kCompanions; break;
    default: return;
  }
  // A new young rider doesn't start from a grown-up's numbers (nor a new
  // grown-up from a child's, having stepped past those ages).
  if (editing_ >= 0 || wasYoung == draft_.young()) return;
  const Profile d;
  if (draft_.young() && draft_.ftp == d.ftp && draft_.riderKg == d.riderKg) draft_.ftp = kYoungFtp, draft_.riderKg = kYoungKg;
  else if (!draft_.young() && draft_.ftp == kYoungFtp && draft_.riderKg == kYoungKg) draft_.ftp = d.ftp, draft_.riderKg = d.riderKg;
}

std::string RidersScreen::fieldText(int f) const {
  switch (f) {
    case Name: return draft_.name;
    case Age: return draft_.age == 0 ? "Not given" : std::to_string(draft_.age);
    case Weight: return num(draft_.riderKg) + " kg";
    case BikeWeight: return num(draft_.bikeKg) + " kg";
    case Ftp: return num(std::round(draft_.ftp)) + " W";
    case MaxHr: return draft_.maxHr > 0 ? std::to_string(draft_.maxHr) + " bpm" : "Auto: " + std::to_string(maxHrOf(draft_).bpm) + " bpm";
    case Kit: return kJerseys[draft_.jersey].name;
    case Goal: return draft_.weeklyGoal == 0 ? "No goal" : std::to_string(draft_.weeklyGoal);
    case Friend: return companionName(CompanionKind(draft_.companion));
    default: return "";
  }
}

void RidersScreen::saveDraft() {
  // Hills at their gentlest to begin with on a young rider's Today's trail;
  // "too easy" after a ride turns them up.
  const bool was = editing_ >= 0 && profiles_.list[size_t(editing_)].young();
  if (draft_.young() != was) draft_.rides[size_t(kTodayCard)].difficulty = draft_.young() ? kYoungDifficulty : 100;
  if (editing_ < 0) profiles_.list.push_back(draft_), editing_ = riders() - 1;
  else profiles_.list[size_t(editing_)] = draft_;
  profiles_.last = editing_;
  profiles_.save();
  describe();
  at_ = At::List;
  cursor_ = editing_;
}

void RidersScreen::stepLevel(int l, int dir) {
  if (l == On) {
    mix_.muted = !mix_.muted;
  } else {
    float* v[] = {nullptr, &mix_.master, &mix_.ambient, &mix_.bike, &mix_.game};
    if (l < Master || l > Game) return;
    *v[l] = std::clamp(std::round(*v[l] * 10 + float(dir)) / 10, 0.0f, 1.0f);
  }
  mixChanged_ = true;
}

std::string RidersScreen::levelText(int l) const {
  const float v[] = {0, mix_.master, mix_.ambient, mix_.bike, mix_.game};
  if (l == On) return mix_.muted ? "Off" : "On";
  return l < Done ? std::to_string(int(std::lround(v[l] * 100))) + "%" : "";
}

void RidersScreen::typeLetter(int l) {
  if (l == kDoneKey) {
    while (!name_.empty() && name_.back() == ' ') name_.pop_back();
    if (!name_.empty()) draft_.name = name_;
    at_ = At::Edit, cursor_ = Name;
  } else if (l == kDeleteKey) {
    if (!name_.empty()) name_.pop_back();
  } else if (name_.size() < kNameMax) {
    const bool first = name_.empty() || name_.back() == ' ' || name_.back() == '-';
    if (l == kSpaceKey) {
      if (!first) name_ += ' ';
    } else {
      const char c = kLetters[l];
      name_ += first || c < 'A' ? c : char(c - 'A' + 'a');
    }
  }
}

RidersScreen::Go RidersScreen::frame(const Input& in, const std::vector<MenuEvent>& touches) {
  Go go = Go::Stay;
  // The handlebars.
  for (const MenuEvent& e : touches) {
    const bool pick = e.kind == MenuEvent::Choose;
    switch (at_) {
      case At::List:
        if (e.kind == MenuEvent::Back) go = Go::Ride;
        else if (pick && e.value >= 0 && e.value < riders() + Extras) cursor_ = e.value, go = chooseRow(e.value);
        break;
      case At::Edit:
        if (e.kind == MenuEvent::Back) at_ = At::List, cursor_ = profiles_.last;
        else if (pick && e.value >= 0 && e.value < fields()) cursor_ = e.value, chooseField(e.value);
        break;
      case At::Value:
        if (e.kind == MenuEvent::Less) step(cursor_, -1);
        else if (e.kind == MenuEvent::More) step(cursor_, 1);
        else if (e.kind == MenuEvent::Back || e.kind == MenuEvent::Act) at_ = At::Edit;
        break;
      case At::Name:
        if (e.kind == MenuEvent::Back) at_ = At::Edit;
        break;
      case At::Sound:
        // (A tap turns a volume up a step, and round to nothing from the top.)
        if (e.kind == MenuEvent::Back || e.kind == MenuEvent::Act || (pick && e.value == Done)) at_ = At::List, cursor_ = profiles_.last;
        else if (pick && e.value >= 0 && e.value < Done) {
          cursor_ = e.value;
          if (levelText(cursor_) == "100%")
            for (int i = 0; i < 10; i++) stepLevel(cursor_, -1);
          else stepLevel(cursor_, 1);
        }
        break;
    }
    if (go != Go::Stay) return go;
  }
  // The gamepad.
  const int up = (in.pressed(Action::Down) ? 1 : 0) - (in.pressed(Action::Up) ? 1 : 0);
  const int side = (in.pressed(Action::Right) ? 1 : 0) - (in.pressed(Action::Left) ? 1 : 0);
  const bool a = in.pressed(Action::Accept), b = in.pressed(Action::Back);
  switch (at_) {
    case At::List:
      cursor_ = std::clamp(cursor_ + up, 0, riders() + Extras - 1);
      if (a) go = chooseRow(cursor_);
      else if (b) go = Go::Ride;
      else if (in.pressed(Action::Camera) && cursor_ < riders()) edit(cursor_);
      break;
    case At::Value:
      if (up == 0 && side == 0 && !a && !b) break;
      at_ = At::Edit;  // (the TV steps a field where it is)
      [[fallthrough]];
    case At::Edit:
      if (up != 0) sureRemove_ = false;
      cursor_ = std::clamp(cursor_ + up, 0, fields() - 1);
      if (side != 0) step(cursor_, side);
      if (a && (cursor_ == Name || cursor_ >= Save)) chooseField(cursor_);
      else if (a && cursor_ == Ftp && estimate_ > 0) draft_.ftp = float(estimate_);
      else if (b) at_ = At::List, cursor_ = profiles_.last;
      break;
    case At::Name:
      letter_ = std::clamp(letter_ + side, 0, kKeys - 1);
      if (up != 0 && letter_ + up * kKeyCols >= 0) letter_ = std::min(kKeys - 1, letter_ + up * kKeyCols);
      if (a) typeLetter(letter_);
      else if (b && !name_.empty()) typeLetter(kDeleteKey);
      else if (b) at_ = At::Edit;
      break;
    case At::Sound:
      cursor_ = std::clamp(cursor_ + up, 0, Levels - 1);
      if (side != 0) stepLevel(cursor_, side);
      if (b || (a && cursor_ == Done)) at_ = At::List, cursor_ = profiles_.last;
      else if (a && cursor_ == On) stepLevel(On, 1);
      break;
  }
  if (go != Go::Stay) return go;
  switch (at_) {
    case At::List: drawList(); break;
    case At::Name: drawName(); break;
    case At::Sound: drawSound(); break;
    default: drawEdit(); break;
  }
  return go;
}

GameMenu RidersScreen::handlebar() const {
  GameMenu m;
  m.layout = GameMenu::List;
  m.back = true;
  m.key = int(at_) * 100;
  switch (at_) {
    case At::List:
      m.title = "Who's riding?";
      for (const Profile& p : profiles_.list) m.items.push_back({p.name, p.young() ? "Under 14" : "FTP " + num(std::round(p.ftp)) + " W"});
      for (int e = 0; e < Extras; e++) m.items.push_back({extraText(e), ""});
      m.selected = cursor_;
      m.key += riders();
      break;
    case At::Edit:
      m.title = editing_ < 0 ? "New rider" : draft_.name;
      for (int f = 0; f < fields(); f++) m.items.push_back({f == Remove && sureRemove_ ? "Tap again to remove" : kFieldNames[f], fieldText(f)});
      m.selected = cursor_;
      break;
    case At::Value:
      m.layout = GameMenu::Value;
      m.title = kFieldNames[cursor_];
      m.action = "Done";
      m.items.push_back({fieldText(cursor_), ""});
      m.selected = 0;
      m.key += cursor_;
      break;
    case At::Name:
      m.layout = GameMenu::None;
      m.title = "Spell the name on the TV";
      break;
    case At::Sound:
      m.title = "Sound";
      for (int l = 0; l < Levels; l++) m.items.push_back({kLevelNames[l], levelText(l)});
      m.selected = cursor_;
      break;
  }
  return m;
}

// --- drawing -----------------------------------------------------------------

void RidersScreen::title(const std::string& t, const std::string& sub) const {
  const float k = K(), W = float(GetScreenWidth());
  hud_.titleBand();
  hud_.textOnScene(t, W / 2, 70 * k, 84 * k, WHITE, 1);
  if (!sub.empty()) hud_.textOnScene(sub, W / 2, 170 * k, 30 * k, {255, 255, 255, 235}, 1);
}

void RidersScreen::hint(const std::string& h) const {
  const float k = K(), W = float(GetScreenWidth()), H = float(GetScreenHeight());
  const float w = hud_.measure(h, 26 * k) + 60 * k;
  hud_.panel({W / 2 - w / 2, H - 80 * k, w, 50 * k});
  hud_.text(h, W / 2, H - 68 * k, 26 * k, kSoft, 1);
}

void RidersScreen::drawList() const {
  const float k = K(), W = float(GetScreenWidth());
  title("Who's riding?", "");
  const int n = riders();
  // The riders as cards, then the rest as shorter rows.
  const float cw = 860 * k, x = W / 2 - cw / 2, small = 62 * k, gap = 12 * k;
  const float room = 780 * k - float(Extras) * (small + gap);
  const float ch = std::min(128 * k, room / float(n) - gap);
  float y = 200 * k;
  for (int i = 0; i < n; i++, y += ch + gap) {
    const Profile& p = profiles_.list[size_t(i)];
    const Rectangle r{x, y, cw, ch};
    const bool on = i == cursor_;
    hud_.panel(r, on ? kCardOn : kCard);
    if (on) DrawRectangleRoundedLinesEx(r, 0.28f, 8, 4 * k, kAccent);
    const Vector2 c{r.x + 58 * k, r.y + ch / 2};
    DrawCircleV(c, ch * 0.29f, kJerseys[p.jersey].colour);
    DrawCircleV(c, ch * 0.12f, kJerseys[p.jersey].trim);
    hud_.textFit(p.name, r.x + 110 * k, r.y + ch * 0.12f, ch * 0.42f, 400 * k, kInk);
    hud_.textFit(about_[size_t(i)], r.x + 110 * k, r.y + ch * 0.58f, std::max(ch * 0.24f, 26 * k), cw - 140 * k, kSoft);
  }
  for (int e = 0; e < Extras; e++, y += small + gap) {
    const Rectangle r{x, y, cw, small};
    const bool on = n + e == cursor_;
    hud_.panel(r, on ? kCardOn : kCard);
    if (on) DrawRectangleRoundedLinesEx(r, 0.28f, 8, 4 * k, kAccent);
    hud_.textFit(extraText(e), r.x + cw / 2, r.y + 14 * k, 30 * k, cw - 60 * k, kAccent, 1);
  }
  hint("Up/Down: choose   A: go   Y: change a rider   B: back to the rides");
}

void RidersScreen::drawEdit() const {
  const float k = K(), W = float(GetScreenWidth());
  title(editing_ < 0 ? "New rider" : draft_.name, "");
  const float cw = 980 * k, rh = 66 * k, x = W / 2 - cw / 2, y0 = 220 * k;
  hud_.panel({x - 20 * k, y0 - 16 * k, cw + 40 * k, float(fields()) * rh + 26 * k}, kCard);
  for (int f = 0; f < fields(); f++) {
    const float y = y0 + float(f) * rh;
    const bool on = f == cursor_;
    if (on) DrawRectangleRounded({x, y, cw, rh - 8 * k}, 0.3f, 8, kLit);
    if (f >= Save) {
      hud_.text(f == Remove && sureRemove_ ? "Press A again to remove " + draft_.name : kFieldNames[f], x + cw / 2, y + 13 * k, 34 * k,
                f == Save ? kAccent : kSoft, 1);
      continue;
    }
    hud_.text(kFieldNames[f], x + 26 * k, y + 16 * k, 30 * k, kSoft);
    const std::string v = fieldText(f);
    const bool steps = f != Name;
    hud_.text(on && steps ? "<  " + v + "  >" : v, x + 330 * k, y + 13 * k, 34 * k, kInk);
    std::string note;
    if (f == Name && on) note = "A: spell it";
    if (f == Age && draft_.young()) note = "Under 14: free rides, stickers";
    if (f == Ftp) note = estimate_ > 0 ? "A: use " + std::to_string(estimate_) + " W, from your rides" : "Rides raise it if it's low";
    if (f == Friend && on) note = draft_.companion ? "Runs at your best pace" : "A dog or cat on the trail";
    if (f == Kit) {
      const Vector2 c{x + cw - 50 * k, y + rh / 2 - 4 * k};
      DrawCircleV(c, 22 * k, kJerseys[draft_.jersey].colour);
      DrawCircleV(c, 9 * k, kJerseys[draft_.jersey].trim);
    }
    if (!note.empty()) hud_.textFit(note, x + cw - 26 * k, y + 19 * k, 26 * k, 380 * k, kSoft, -1);
  }
  hint("Up/Down: choose   Left/Right: change   A: pick   B: back without saving");
}

void RidersScreen::drawName() const {
  const float k = K(), W = float(GetScreenWidth());
  title("What's their name?", "");
  const float bw = 700 * k;
  hud_.panel({W / 2 - bw / 2, 220 * k, bw, 96 * k}, kCardOn);
  hud_.textFit(name_ + "_", W / 2, 238 * k, 56 * k, bw - 40 * k, kInk, 1);
  const float s = 100 * k, gap = 14 * k, x0 = W / 2 - (float(kKeyCols) * s + float(kKeyCols - 1) * gap) / 2, y0 = 350 * k;
  for (int i = 0; i < kKeys; i++) {
    // The last row's three are wider: Space, Delete, Done.
    const bool wide = i >= kChars;
    const float w = wide ? (float(kKeyCols) * s + float(kKeyCols - 1) * gap - 2 * gap) / 3 : s;
    const Rectangle r{wide ? x0 + float(i - kChars) * (w + gap) : x0 + float(i % kKeyCols) * (s + gap), y0 + float(i / kKeyCols) * (s + gap), w, s};
    const bool on = i == letter_;
    hud_.panel(r, on ? kCardOn : kCard);
    if (on) DrawRectangleRoundedLinesEx(r, 0.28f, 8, 4 * k, kAccent);
    const std::string t = i == kSpaceKey ? "Space" : i == kDeleteKey ? "Delete" : i == kDoneKey ? "Done" : std::string(1, kLetters[i]);
    hud_.text(t, r.x + w / 2, r.y + 26 * k, 44 * k, i == kDoneKey ? kAccent : kInk, 1);
  }
  hint("Arrows: choose   A: pick   B: delete");
}

void RidersScreen::drawSound() const {
  const float k = K(), W = float(GetScreenWidth());
  title("Sound", "");
  const float cw = 1000 * k, rh = 92 * k, x = W / 2 - cw / 2, y0 = 240 * k;
  hud_.panel({x - 20 * k, y0 - 20 * k, cw + 40 * k, Levels * rh + 30 * k}, kCard);
  const float v[] = {0, mix_.master, mix_.ambient, mix_.bike, mix_.game};
  for (int i = 0; i < Levels; i++) {
    const float y = y0 + float(i) * rh;
    if (i == cursor_) DrawRectangleRounded({x, y, cw, rh - 10 * k}, 0.3f, 8, kLit);
    if (i == Done) {
      hud_.text("Done", x + cw / 2, y + 18 * k, 36 * k, kAccent, 1);
      continue;
    }
    const bool plain = !*kLevelAbout[i];
    hud_.text(kLevelNames[i], x + 26 * k, y + (plain ? 22 : 12) * k, 34 * k, kInk);
    if (!plain) hud_.textFit(kLevelAbout[i], x + 26 * k, y + 52 * k, 26 * k, 400 * k, kSoft);
    if (i == On) {
      hud_.text("<  " + levelText(On) + "  >", x + 450 * k, y + 20 * k, 36 * k, kInk);
      continue;
    }
    const Rectangle bar{x + 450 * k, y + 28 * k, 400 * k, 26 * k};
    DrawRectangleRounded(bar, 0.5f, 8, {0, 0, 0, 30});
    if (v[i] > 0) DrawRectangleRounded({bar.x, bar.y, bar.width * v[i], bar.height}, 0.5f, 8, mix_.muted ? kSoft : kAccent);
    hud_.text(levelText(i), bar.x + bar.width + 26 * k, y + 18 * k, 34 * k, kInk);
  }
  hint("Up/Down: choose   Left/Right: change   B: back");
}

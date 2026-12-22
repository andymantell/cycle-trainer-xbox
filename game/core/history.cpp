#include "history.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>

#include "draw2d.h"
#include "portable.h"
#include "results.h"
#include "rewards.h"

namespace {
float K() { return GetScreenHeight() / 1080.0f; }
const Color kCard{255, 252, 245, 235};
const char* const kTabs[] = {"Weeks", "Rides", "Bests", "Stickers"};
// A five-pointed star, for a week that met its goal.
void drawStar(Vector2 c, float r, Color col) {
  Vector2 pts[10];
  for (int i = 0; i < 10; i++) {
    float a = -PI / 2 + float(i) * PI / 5, rr = i % 2 ? r * 0.45f : r;
    pts[i] = {c.x + std::cos(a) * rr, c.y + std::sin(a) * rr};
  }
  for (int i = 0; i < 10; i++) DrawTriangle(c, pts[(i + 1) % 10], pts[i], col);
}
std::string hoursText(float seconds) {
  int m = int(std::lround(seconds / 60));
  char b[24];
  if (m < 60) std::snprintf(b, sizeof b, "%d min", m);
  else std::snprintf(b, sizeof b, "%dh%02d", m / 60, m % 60);
  return b;
}
const Color kFatigue{236, 120, 60, 255}, kBarOff{160, 176, 196, 255};
std::string whenText(long when, const char* how) {
  char b[48] = "";
  std::time_t t = std::time_t(when);
  std::tm lt{};
  if (when > 0 && localtime_r(&t, &lt)) std::strftime(b, sizeof b, how, &lt);
  return b;
}
}  // namespace

void HistoryScreen::open(const Profiles& ps, long now) {
  p_ = ps.list[size_t(ps.last)];
  now_ = now;
  const std::string dir = p_.id.empty() ? std::string() : ps.ridesDir(p_);
  history_ = dir.empty() ? std::vector<RideSummary>{} : loadRides(dir);
  rides_ = history_;
  weekList_ = recentWeeks(history_, p_.ftp, now_, 12, p_.weeklyGoal);
  trend_ = trainingTrend(history_, p_.ftp, now_, 84);
  streak_ = weekStreak(history_, now_, p_.weeklyGoal);
  bests_ = dir.empty() ? Bests{} : loadBests(dir);
  if (bests_.longest.value <= 0) seedBests(bests_, history_);
  std::reverse(history_.begin(), history_.end());
  tab_ = p_.young() ? Stickers : Weeks;
  top_ = 0;
}

int HistoryScreen::tabs() const { return p_.young() ? 4 : 3; }

void HistoryScreen::hint(const std::string& h) const {
  const float k = K(), W = float(GetScreenWidth()), H = float(GetScreenHeight());
  const float w = hud_.measure(h, 26 * k) + 60 * k;
  hud_.panel({W / 2 - w / 2, H - 80 * k, w, 50 * k});
  hud_.text(h, W / 2, H - 68 * k, 26 * k, kSoft, 1);
}

void HistoryScreen::scroll(const Input& in, int shown, int n) {
  if (in.pressed(Action::Down)) top_++;
  if (in.pressed(Action::Up)) top_--;
  top_ = std::clamp(top_, 0, std::max(0, n - shown));
}

GameMenu HistoryScreen::handlebar() const {
  GameMenu m;
  m.layout = GameMenu::List;
  m.title = p_.name + "'s rides";
  m.back = true;
  for (int i = 0; i < tabs(); i++) m.items.push_back({kTabs[i], ""});
  m.selected = tab_;
  return m;
}

bool HistoryScreen::frame(const Input& in, const std::vector<MenuEvent>& touches) {
  const int nt = tabs();
  bool done = in.pressed(Action::Back) || in.pressed(Action::Accept);
  for (const MenuEvent& e : touches) {
    if (e.kind == MenuEvent::Back) done = true;
    else if (e.kind == MenuEvent::Choose && e.value >= 0 && e.value < nt) tab_ = e.value, top_ = 0;
  }
  if (in.pressed(Action::Right) || in.pressed(Action::ShiftUp)) tab_ = (tab_ + 1) % nt, top_ = 0;
  if (in.pressed(Action::Left) || in.pressed(Action::ShiftDown)) tab_ = (tab_ + nt - 1) % nt, top_ = 0;
  const float k = K(), W = float(GetScreenWidth());
  float total = 0, km = 0;
  for (auto& r : history_) total += r.seconds, km += r.distance / 1000;
  char sub[128];
  std::snprintf(sub, sizeof sub, "%zu ride%s  \xC2\xB7  %.0f km  \xC2\xB7  %s in the saddle", history_.size(),
                history_.size() == 1 ? "" : "s", double(km), clockText(total).c_str());
  hud_.titleBand();
  hud_.textOnScene(p_.name + "'s rides", W / 2, 70 * k, 84 * k, WHITE, 1);
  hud_.textOnScene(history_.empty() ? "None yet: they appear here once ridden" : sub, W / 2, 170 * k, 30 * k, {255, 255, 255, 235}, 1);
  const float tbw = 220 * k, tbh = 50 * k, ty = 216 * k, tx = W / 2 - (float(nt) * tbw + float(nt - 1) * 16 * k) / 2;
  for (int i = 0; i < nt; i++) {
    const Rectangle r{tx + float(i) * (tbw + 16 * k), ty, tbw, tbh};
    hud_.panel(r, i == tab_ ? kAccent : kCard);
    hud_.text(kTabs[i], r.x + tbw / 2, r.y + 9 * k, 30 * k, i == tab_ ? WHITE : kInk, 1);
  }
  if (tab_ == Weeks) weeksView();
  else if (tab_ == Rides) ridesTable(in);
  else if (tab_ == BestsTab) bestsView(in);
  else stickersView();
  return done;
}

void HistoryScreen::weeksView() {
  float k = K(), W = float(GetScreenWidth());
  const Profile& p = p_;
  const bool young = p.young(), adult = !young;
  const int goal = p.weeklyGoal;
  const WeekSummary& wk = weekList_.back();
  const TrainingState& now = trend_.back();

  // The tiles: this week, the streak, then load numbers (adults) or this
  // week's time and distance (young riders).
  const int nt = adult ? 5 : 4;
  float tw = (adult ? 300 : 380) * k, th = 180 * k, gap = 24 * k;
  float x0 = W / 2 - (float(nt) * tw + float(nt - 1) * gap) / 2, y0 = 300 * k;
  auto tile = [&](int i, const std::string& big, const std::string& sub, const char* label, Color bigCol = kInk) {
    Rectangle r{x0 + float(i) * (tw + gap), y0, tw, th};
    hud_.panel(r);
    hud_.text(big, r.x + tw / 2, r.y + 18 * k, 60 * k, bigCol, 1);
    if (!sub.empty()) hud_.text(sub, r.x + tw / 2, r.y + 92 * k, 24 * k, kSoft, 1);
    hud_.text(label, r.x + tw / 2, r.y + 140 * k, 24 * k, kSoft, 1);
    return r;
  };
  {
    std::string big = goal > 0 ? std::to_string(wk.rides) + " of " + std::to_string(goal) : std::to_string(wk.rides);
    Rectangle r = tile(0, big, "", goal > 0 ? "RIDES THIS WEEK" : "RIDES THIS WEEK (NO GOAL SET)",
                       wk.goalMet ? kAccent : kInk);
    // A dot a day, Monday first, filled on the days ridden; today ringed.
    const char* letters = "MTWTFSS";
    int today = int((now_ - wk.start) / 86400);
    float dr = 15 * k, step = std::min(40 * k, (tw - 40 * k) / 7), dx0 = r.x + tw / 2 - step * 3;
    for (int d = 0; d < 7; d++) {
      Vector2 c{dx0 + float(d) * step, r.y + 108 * k};
      if (wk.days[d]) DrawCircleV(c, dr, kAccent);
      else DrawCircleV(c, dr, {0, 0, 0, 22});
      if (d == today) DrawRing(c, dr + 2 * k, dr + 5 * k, 0, 360, 24, kInk);
      std::string l(1, letters[d]);
      hud_.text(l, c.x, c.y - 10 * k, 18 * k, wk.days[d] ? WHITE : kSoft, 1);
    }
  }
  {
    std::string sub = goal <= 0 ? "Set one in Change" : streak_ == 0 ? "Meet the goal to start one"
                                                    : streak_ == 1 ? "week" : "weeks in a row";
    Rectangle r = tile(1, std::to_string(streak_), sub, "WEEK STREAK");
    if (streak_ > 0) drawStar({r.x + tw / 2 + hud_.measure(std::to_string(streak_), 60 * k) / 2 + 30 * k, r.y + 52 * k},
                              20 * k, {245, 190, 40, 255});
  }
  if (adult) {
    char b[3][16];
    std::snprintf(b[0], 16, "%d", int(std::lround(now.fitness)));
    std::snprintf(b[1], 16, "%d", int(std::lround(now.fatigue)));
    const int form = int(std::lround(now.form()));
    std::snprintf(b[2], 16, form == 0 ? "%d" : "%+d", form);
    tile(2, b[0], "Load, last 6 weeks", "FITNESS", kAccent);
    tile(3, b[1], "Load, last week", "FATIGUE", kFatigue);
    tile(4, b[2], formWord(now.form()), "FORM");
  } else {
    char b[16];
    std::snprintf(b, 16, "%.1f km", double(wk.distance / 1000));
    tile(2, hoursText(wk.seconds), "", "TIME THIS WEEK");
    tile(3, b, "", "DISTANCE THIS WEEK");
  }

  // The charts: time each week, and (adults) fitness and fatigue by day.
  float full = float(nt) * tw + float(nt - 1) * gap, cy = 520 * k, ch = 400 * k;
  float bw = adult ? (full - gap) * 0.5f : full;
  {
    Rectangle pr{x0, cy, bw, ch};
    hud_.panel(pr);
    hud_.text("Time each week", pr.x + 24 * k, pr.y + 16 * k, 28 * k, kInk);
    if (goal > 0) {
      drawStar({pr.x + pr.width - 230 * k, pr.y + 32 * k}, 13 * k, {245, 190, 40, 255});
      hud_.text("goal met", pr.x + pr.width - 210 * k, pr.y + 18 * k, 22 * k, kSoft);
    }
    const int n = int(weekList_.size());
    float hi = 3600;
    for (auto& w : weekList_) hi = std::max(hi, w.seconds);
    float base = pr.y + ch - 50 * k, span = ch - 150 * k, slot = (pr.width - 48 * k) / float(n);
    for (int i = 0; i < n; i++) {
      const WeekSummary& w = weekList_[size_t(i)];
      float bx = pr.x + 24 * k + float(i) * slot, h = w.seconds / hi * span;
      Rectangle bar{bx + slot * 0.18f, base - h, slot * 0.64f, h};
      if (h > 0) DrawRectangleRec(bar, w.goalMet ? kAccent : kBarOff);
      else DrawRectangleRec({bar.x, base - 2 * k, bar.width, 2 * k}, kBarOff);
      if (w.seconds > 0) hud_.text(hoursText(w.seconds), bx + slot / 2, base - h - 26 * k, 20 * k, kSoft, 1);
      if (w.goalMet) drawStar({bx + slot / 2, base - h - 42 * k}, 11 * k, {245, 190, 40, 255});
      if (young || i % 2 == (n - 1) % 2) {
        const std::string d = i == n - 1 ? "This week" : whenText(w.start, "%d %b");
        hud_.text(d, bx + slot / 2, base + 10 * k, 18 * k, i == n - 1 ? kInk : kSoft, 1);
      }
    }
  }
  if (adult) {
    Rectangle pr{x0 + bw + gap, cy, bw, ch};
    hud_.panel(pr);
    hud_.text("Fitness and fatigue", pr.x + 24 * k, pr.y + 16 * k, 28 * k, kInk);
    float lx = pr.x + pr.width - 300 * k;
    DrawRectangleRec({lx, pr.y + 30 * k, 24 * k, 6 * k}, kAccent);
    hud_.text("fitness", lx + 32 * k, pr.y + 18 * k, 22 * k, kSoft);
    DrawRectangleRec({lx + 140 * k, pr.y + 30 * k, 24 * k, 6 * k}, kFatigue);
    hud_.text("fatigue", lx + 172 * k, pr.y + 18 * k, 22 * k, kSoft);
    float hi = 30;
    for (auto& t : trend_) hi = std::max({hi, t.fitness, t.fatigue});
    hi *= 1.1f;
    float gx = pr.x + 60 * k, gw = pr.width - 84 * k, base = pr.y + ch - 50 * k, span = ch - 130 * k;
    for (float v : {0.0f, hi / 2, hi}) {
      float y = base - v / hi * span;
      DrawLineEx({gx, y}, {gx + gw, y}, 1 * k, {0, 0, 0, 30});
      hud_.text(std::to_string(int(std::lround(v))), gx - 10 * k, y - 11 * k, 20 * k, kSoft, -1);
    }
    const size_t n = trend_.size();
    auto pt = [&](size_t i, float v) { return Vector2{gx + gw * float(i) / float(n - 1), base - v / hi * span}; };
    for (size_t i = 1; i < n; i++) {
      DrawLineEx(pt(i - 1, trend_[i - 1].fatigue), pt(i, trend_[i].fatigue), 3 * k, kFatigue);
      DrawLineEx(pt(i - 1, trend_[i - 1].fitness), pt(i, trend_[i].fitness), 4 * k, kAccent);
    }
    hud_.text("12 weeks ago", gx, base + 10 * k, 20 * k, kSoft);
    hud_.text("Today", gx + gw, base + 10 * k, 20 * k, kSoft, -1);
  }
  hint("Left/Right: more   B: back");
}

void HistoryScreen::ridesTable(const Input& in) {
  float k = K(), W = float(GetScreenWidth());
  const bool load = !p_.young();
  const float ftp = p_.ftp;
  const int shown = 11, n = int(history_.size());
  scroll(in, shown, n);
  std::vector<const char*> heads{"When", "Ride", "Time", "Distance", "Climbing", "Average", "Normalised", "Heart", "Felt"};
  std::vector<float> cols{0, 270, 560, 700, 860, 1010, 1160, 1320, 1470};
  if (load) {
    heads.insert(heads.end() - 2, "Load");
    cols = {0, 250, 520, 650, 800, 950, 1090, 1250, 1350, 1480};
  }
  const int nc = int(heads.size());
  float tw = 1640 * k, x0 = W / 2 - tw / 2, y0 = 300 * k, rh = 54 * k;
  hud_.panel({x0 - 20 * k, y0 - 16 * k, tw + 40 * k, (std::min(n, shown) + 1) * rh + 30 * k}, kCard);
  for (int c = 0; c < nc; c++) hud_.text(heads[size_t(c)], x0 + cols[size_t(c)] * k + 16 * k, y0, 24 * k, kSoft);
  for (int i = 0; i < std::min(shown, n - top_); i++) {
    const RideSummary& r = history_[size_t(top_ + i)];
    float y = y0 + float(i + 1) * rh;
    const std::string when = whenText(r.start, "%a %d %b %H:%M");
    char v[7][32];
    std::snprintf(v[0], 32, "%s", clockText(r.seconds).c_str());
    std::snprintf(v[1], 32, "%.1f km", double(r.distance / 1000));
    std::snprintf(v[2], 32, "%d m", int(std::lround(r.climbed)));
    std::snprintf(v[3], 32, "%d W", int(std::lround(r.avgPower)));
    std::snprintf(v[4], 32, "%d W", int(std::lround(r.normPower)));
    std::snprintf(v[5], 32, "%d", int(std::lround(rideLoad(r, ftp))));
    std::snprintf(v[6], 32, "%s", feelName(r.feel));
    char hr[32] = "-";
    if (r.avgHeartRate > 0) std::snprintf(hr, sizeof hr, "%d bpm", int(std::lround(r.avgHeartRate)));
    std::vector<std::string> cells{when, r.workout, v[0], v[1], v[2], v[3], v[4], hr, v[6]};
    if (load) cells.insert(cells.end() - 2, v[5]);
    for (int c = 0; c < nc; c++) hud_.text(cells[size_t(c)], x0 + cols[size_t(c)] * k + 16 * k, y + 6 * k, 28 * k, kInk);
  }
  hint(std::string(n > shown ? "Up/Down: scroll   " : "") + "Left/Right: more   B: back");
}

void HistoryScreen::bestsView(const Input& in) {
  float k = K(), W = float(GetScreenWidth());
  const Bests& b = bests_;
  auto day = [](long when) { return whenText(when, "%d %b %Y"); };
  // The numbers, as tiles: power over four lengths of time, the longest
  // ride and the most climbing.
  const float tw = 250 * k, th = 150 * k, gap = 20 * k, x0 = W / 2 - (6 * tw + 5 * gap) / 2, y0 = 296 * k;
  for (int i = 0; i < 6; i++) {
    const Best& v = i < kBestCount ? b.power[i] : i == 4 ? b.longest : b.climbed;
    char val[32] = "-";
    if (v.value > 0) {
      if (i < kBestCount) std::snprintf(val, sizeof val, "%d W", int(std::lround(v.value)));
      else if (i == 4) std::snprintf(val, sizeof val, "%.1f km", double(v.value / 1000));
      else std::snprintf(val, sizeof val, "%d m", int(std::lround(v.value)));
    }
    std::string label = i < kBestCount ? std::string(bestLabel(i)) + " POWER" : i == 4 ? "LONGEST RIDE" : "MOST CLIMBING";
    for (char& ch : label) ch = char(std::toupper(static_cast<unsigned char>(ch)));
    Rectangle r{x0 + float(i) * (tw + gap), y0, tw, th};
    hud_.panel(r, kCard);
    hud_.text(val, r.x + tw / 2, r.y + 16 * k, 54 * k, kInk, 1);
    hud_.text(label, r.x + tw / 2, r.y + 80 * k, 24 * k, kSoft, 1);
    hud_.text(day(v.when), r.x + tw / 2, r.y + 110 * k, 24 * k, kSoft, 1);
  }
  // The fastest time up each climb, the latest ridden first.
  const int shown = 8, n = int(b.climbs.size());
  scroll(in, shown, n);
  const float cw = 1560 * k, cx = W / 2 - cw / 2, cy = 486 * k, rh = 52 * k;
  hud_.panel({cx - 20 * k, cy - 16 * k, cw + 40 * k, (std::max(1, std::min(n, shown)) + 1) * rh + 30 * k}, kCard);
  const char* heads[] = {"Climb", "Best time", "Height gained", "Difficulty", "When"};
  const float cols[] = {0, 620, 860, 1100, 1300};
  for (int c = 0; c < 5; c++) hud_.text(heads[c], cx + cols[c] * k + 16 * k, cy, 24 * k, kSoft);
  if (n == 0) hud_.text("No climbs yet: reach a summit and its time goes here", cx + 16 * k, cy + rh + 6 * k, 28 * k, kSoft);
  for (int i = 0; i < std::min(shown, n - top_); i++) {
    const ClimbTime& c = b.climbs[size_t(n - 1 - top_ - i)];
    float y = cy + float(i + 1) * rh;
    std::string cells[] = {c.name, clockText(c.seconds), std::to_string(int(std::lround(c.metres))) + " m",
                           std::to_string(c.difficulty) + "%", day(c.when)};
    for (int col = 0; col < 5; col++) hud_.text(cells[col], cx + cols[col] * k + 16 * k, y + 6 * k, 28 * k, kInk);
  }
  hint(std::string(n > shown ? "Up/Down: scroll   " : "") + "Left/Right: more   B: back  \xC2\xB7  ride a route again to beat your time");
}

void HistoryScreen::stickersView() {
  float k = K(), W = float(GetScreenWidth());
  const Profile& p = p_;
    const Progress pr = progress(rides_, p.weeklyGoal);
  const std::vector<int> got = earned(pr);
  const auto& all = allStickers();
  char head[96];
  std::snprintf(head, sizeof head, "%zu of %zu stickers  \xC2\xB7  for riding, not for going fast", got.size(), all.size());
  hud_.textOnPill(head, W / 2, 282 * k, 24 * k);
  // A column for each kind, its stickers top to bottom, easiest first.
  const int kinds = 6;
  const float cw = 290 * k, gap = 20 * k, x0 = W / 2 - (kinds * cw + (kinds - 1) * gap) / 2, y0 = 324 * k, rh = 100 * k;
  for (int c = 0; c < kinds; c++) {
    float x = x0 + float(c) * (cw + gap);
    hud_.panel({x, y0, cw, 46 * k + 6 * rh}, kCard);
    hud_.text(kindName(StickerKind(c)), x + cw / 2, y0 + 10 * k, 28 * k, kSoft, 1);
    int row = 0;
    for (size_t i = 0; i < all.size(); i++) {
      if (int(all[i].kind) != c) continue;
      const bool have = std::find(got.begin(), got.end(), int(i)) != got.end();
      float y = y0 + 46 * k + float(row++) * rh;
      drawSticker(all[i], {x + 54 * k, y + rh / 2}, 38 * k, have, hud_);
      hud_.text(all[i].name, x + 106 * k, y + 22 * k, 28 * k, have ? kInk : kSoft);
      std::string how;
      if (!have) {
        // How far along.
        float v = pr.of(all[i].kind);
        char b[48];
        switch (all[i].kind) {
          case StickerKind::Rides: std::snprintf(b, sizeof b, "%d of %d", int(v), int(all[i].goal)); break;
          case StickerKind::Distance: std::snprintf(b, sizeof b, "%.0f of %.0f km", double(v), double(all[i].goal)); break;
          case StickerKind::Climbing: std::snprintf(b, sizeof b, "%d of %d m", int(v), int(all[i].goal)); break;
          case StickerKind::Hours: std::snprintf(b, sizeof b, "%.1f of %d hours", double(v), int(all[i].goal)); break;
          default: std::snprintf(b, sizeof b, "best so far: %d", int(v)); break;
        }
        how = b;
      }
      hud_.text(have ? "Got it!" : how, x + 106 * k, y + 58 * k, 24 * k, have ? kAccent : kSoft);
    }
  }
  hint(std::string("Left/Right: more   B: back   \xC2\xB7   ") + (p.weeklyGoal > 0 ? "Weeks in a row: meeting the weekly goal of " +
       std::to_string(p.weeklyGoal) + (p.weeklyGoal == 1 ? " ride" : " rides") : std::string("Weeks in a row: a ride each week")));
}


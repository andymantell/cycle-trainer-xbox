#include "ui.h"

#include "ui_style.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace bridge {

namespace {
int abs_i(int v) { return v < 0 ? -v : v; }

void fmt_time(char* out, size_t n, uint32_t s) {
  if (s >= 3600)
    snprintf(out, n, "%u:%02u:%02u", (unsigned)(s / 3600), (unsigned)(s / 60 % 60), (unsigned)(s % 60));
  else
    snprintf(out, n, "%u:%02u", (unsigned)(s / 60), (unsigned)(s % 60));
}

// A heart, r pixels to each lobe's edge: two circles and a triangle.
void heart(Canvas& c, int cx, int cy, int r, Colour col) {
  int lobe = (r + 1) / 2;
  c.circle(cx - lobe, cy - lobe / 2, lobe, col);
  c.circle(cx + lobe, cy - lobe / 2, lobe, col);
  c.triangle(cx - r, cy, cx + r, cy, cx, cy + r, col);
}

// A chevron pointing up or down, w wide.
void chevron(Canvas& c, int cx, int cy, int w, bool up, Colour col) {
  int h = w / 2;
  if (up)
    c.triangle(cx - w / 2, cy + h / 2, cx + w / 2, cy + h / 2, cx, cy - h / 2, col);
  else
    c.triangle(cx - w / 2, cy - h / 2, cx + w / 2, cy - h / 2, cx, cy + h / 2, col);
}

// A card with a number and a small label under it. The number sits in
// `value` (a part of the card, so an icon can share the row).
void stat(Canvas& c, Rect card, Rect value, bool have, const char* text, const char* unit) {
  c.round(card, kRadius, kCard);
  Font f = strlen(text) * font_char_width(Font::Large) <= (size_t)value.w ? Font::Large : Font::Medium;
  c.text(value, f, Align::Centre, have ? kText : kDim, text);
  c.text(Rect{card.x, (int16_t)(card.y + card.h - 21), card.w, 18}, Font::Small, Align::Centre, kDim, unit);
}
Rect value_box(Rect card) { return Rect{card.x, (int16_t)(card.y + 3), card.w, 40}; }

void number(char* out, size_t n, bool have, int v) {
  if (have)
    snprintf(out, n, "%d", v);
  else
    snprintf(out, n, "--");
}

// A status row: a coloured dot, a label, and what it says.
void status_row(Canvas& c, Rect card, Colour dot, const char* label, const char* value, Colour value_col) {
  c.round(card, kRadius, kCard);
  c.circle(card.x + 16, card.y + 16, 5, dot);
  c.text(Rect{(int16_t)(card.x + 30), (int16_t)(card.y + 4), 70, 24}, Font::Small, Align::Left, kDim, label);
  c.text(Rect{(int16_t)(card.x + 100), (int16_t)(card.y + 4), (int16_t)(card.w - 108), 24}, Font::Small, Align::Left,
         value_col, value);
}
}  // namespace

int font_height(Font f) {
  switch (f) {
    case Font::Small: return 16;
    case Font::Medium: return 22;
    case Font::Large: return 36;
    case Font::Huge: return 72;
  }
  return 16;
}

int font_char_width(Font f) {
  switch (f) {
    case Font::Small: return 9;
    case Font::Medium: return 13;
    case Font::Large: return 22;
    case Font::Huge: return 44;
  }
  return 9;
}

const char* state_name(uint8_t state) {
  switch (state) {
    case TL_SCANNING: return "Looking for trainer";
    case TL_CONNECTING: return "Connecting";
    case TL_DISCOVERING: return "Reading trainer";
    case TL_READY: return "Connected";
    case TL_RELEASED: return "Released";
  }
  return "?";
}

// ---------------------------------------------------------------- touch

Gesture GestureReader::update(bool down, int x, int y, uint32_t now) {
  Gesture g;
  if (down && !down_) {  // finger down
    down_ = true;
    moved_ = long_ = false;
    x0_ = x_ = x;
    y0_ = y_ = y;
    t0_ = now;
    return g;
  }
  if (down) {
    x_ = x;
    y_ = y;
    if (abs_i(x - x0_) > kSlop || abs_i(y - y0_) > kSlop) moved_ = true;
    if (!moved_ && !long_ && now - t0_ >= kLongMs) {
      long_ = true;
      g.kind = Gesture::LongPress;
      g.x = (int16_t)x0_;
      g.y = (int16_t)y0_;
    }
    return g;
  }
  if (!down_) return g;
  down_ = false;  // finger up: the last point seen is where it left
  if (long_) return g;
  int dx = x_ - x0_, dy = y_ - y0_;
  g.x = (int16_t)x0_;
  g.y = (int16_t)y0_;
  if (abs_i(dy) >= kSwipe && abs_i(dy) > abs_i(dx))
    g.kind = dy < 0 ? Gesture::SwipeUp : Gesture::SwipeDown;
  else if (abs_i(dx) >= kSwipe && abs_i(dx) > abs_i(dy))
    g.kind = dx < 0 ? Gesture::SwipeLeft : Gesture::SwipeRight;
  else if (!moved_)
    g.kind = Gesture::Tap;
  return g;
}

// ---------------------------------------------------------------- the screen

Ui::Screen Ui::screen(const View& v) const {
  if (settings_) return Screen::Settings;
  // The game's menu, once it has sent one. Riding always shows the ride.
  bool riding = v.has_display && v.display.screen == TL_SCREEN_RIDING;
  if (v.game && v.has_menu && v.menu && !riding) return Screen::Menu;
  if (v.game && v.has_choice && v.choice && riding) return Screen::Choice;
  // The game is on its way (launched from here), or has said hello but
  // sent nothing to show yet: it's loading, so no numbers until it has.
  if (!v.game && v.launch == LaunchShow::Started) return Screen::Loading;
  if (v.game && !v.has_display && !v.has_menu) return Screen::Loading;
  if (!v.game && v.launch != LaunchShow::Hidden) return Screen::Launch;  // nothing to ride without the game
  return v.trainer.state == TL_READY ? Screen::Ride : Screen::Status;
}

Action Ui::handle(const Gesture& g, const View& v, uint32_t now) {
  if (settings_ && now - settings_at_ > kSettingsIdleMs) settings_ = false;
  sync_choice(v, now);
  if (g.kind == Gesture::None) return Action::None;
  if (splashing(now)) {  // a touch skips the splash, and does nothing else
    splash_until_ = 0;
    return Action::None;
  }

  if (settings_) {
    settings_at_ = now;
    bool power = v.launch != LaunchShow::Hidden;  // the Xbox is set up: the power page comes first
    if (power && power_page_) {
      if (g.kind == Gesture::SwipeLeft || g.kind == Gesture::SwipeUp ||
          (g.kind == Gesture::Tap && kPowerMore.contains(g.x, g.y))) {
        power_page_ = false;
        xbox_armed_ = false;
        return Action::None;
      }
      if (g.kind != Gesture::Tap) return Action::None;
      if (kPowerBack.contains(g.x, g.y)) {
        settings_ = false;
        return Action::None;
      }
      if (!kPowerOff.contains(g.x, g.y)) return Action::None;
      if (!xbox_armed_) {  // the first tap asks; the second turns it off
        xbox_armed_ = true;
        return Action::None;
      }
      xbox_armed_ = false;
      return Action::XboxOff;
    }
    if (power && (g.kind == Gesture::SwipeRight || g.kind == Gesture::SwipeDown)) {
      power_page_ = true;  // back to the power page
      forget_armed_ = false;
      return Action::None;
    }
    if (g.kind != Gesture::Tap) return Action::None;
    for (int i = 0; i < kSettingsRows; i++) {
      if (!settings_row(i).contains(g.x, g.y)) continue;
      if (i != kRowForget) forget_armed_ = false;
      switch (i) {
        case kRowRelease:
          return v.trainer.state == TL_RELEASED ? Action::TakeTrainer : Action::ReleaseTrainer;
        case kRowForget:
          if (!forget_armed_) {  // the first tap asks; the second forgets
            forget_armed_ = true;
            return Action::None;
          }
          forget_armed_ = false;
          return Action::ForgetTrainer;
        case kRowBrightness:
          return Action::Brightness;
        case kRowWifi:
          return Action::None;  // set up on screen comes in E5
        case kRowBack:
          settings_ = false;
          return Action::None;
      }
    }
    return Action::None;
  }

  if (g.kind == Gesture::LongPress) {
    settings_ = true;
    settings_at_ = now;
    forget_armed_ = xbox_armed_ = false;
    power_page_ = true;
    return Action::None;
  }
  if (screen(v) == Screen::Menu) return handle_menu(g, v, now);
  if (screen(v) == Screen::Choice) return handle_choice(g, v, now);
  if (screen(v) == Screen::Loading) return Action::None;
  if (screen(v) == Screen::Launch)  // the whole screen is the button
    return g.kind == Gesture::Tap && (v.launch == LaunchShow::Ready || v.launch == LaunchShow::Failed)
               ? Action::LaunchGame
               : Action::None;
  if (screen(v) != Screen::Ride || !v.game) return Action::None;  // nobody to tell

  Action a = Action::None;
  // The arrows have only just gone: this tap was on its way to one of them.
  if (g.kind == Gesture::Tap && !kPause.contains(g.x, g.y) && choice_moved_ && now - choice_at_ < kChoiceGraceMs) return a;
  if (g.kind == Gesture::Tap && kPause.contains(g.x, g.y))
    a = Action::Pause;
  else if (g.kind == Gesture::SwipeUp || (g.kind == Gesture::Tap && g.y < kScreenH / 2))
    a = Action::ShiftUp;
  else if (g.kind == Gesture::SwipeDown || (g.kind == Gesture::Tap && g.y >= kScreenH / 2))
    a = Action::ShiftDown;
  if (a != Action::None) {
    flash_until_ = now + kFlashMs;
    flash_up_ = a == Action::ShiftUp;
    flash_pause_ = a == Action::Pause;
  }
  return a;
}

void Ui::draw(Canvas& c, const View& v, uint32_t now) {
  if (settings_ && now - settings_at_ > kSettingsIdleMs) settings_ = false;
  sync_choice(v, now);
  c.fill(Rect{0, 0, kScreenW, kScreenH}, kBack);
  if (!(v.game && v.has_menu && v.menu)) menu_seen_ = false;  // the next menu starts afresh
  if (splashing(now)) {
    draw_splash(c);
    return;
  }
  switch (screen(v)) {
    case Screen::Status: draw_status(c, v); break;
    case Screen::Ride: draw_ride(c, v, now); break;
    case Screen::Settings: draw_settings(c, v); break;
    case Screen::Menu: draw_menu(c, v, now); break;
    case Screen::Choice: draw_choice(c, v, now); break;
    case Screen::Launch: draw_launch(c, v); break;
    case Screen::Loading: draw_loading(c, v); break;
  }
}

void Ui::draw_splash(Canvas& c) {
  draw_emblem(c, kScreenW / 2, 88, 62);
  c.text(Rect{8, 160, 304, 40}, Font::Large, Align::Centre, kText, "Trailhead");
  c.text(Rect{8, 202, 304, 22}, Font::Small, Align::Centre, kDim, "Ride somewhere real");
}

void Ui::draw_status(Canvas& c, const View& v) {
  char buf[64];
  draw_emblem(c, 20, 15, 12);
  c.text(Rect{38, 2, 274, 28}, Font::Medium, Align::Left, kText, "Trailhead");

  // Wi-Fi, with the address big: a rider may need to type it into the game.
  Rect wifi{4, 32, 312, 70};
  if (v.wifi)
    snprintf(buf, sizeof buf, "%.22s", v.ssid);
  else
    snprintf(buf, sizeof buf, "Connecting...");
  status_row(c, wifi, v.wifi ? kGood : kWarn, "Wi-Fi", buf, v.wifi ? kText : kWarn);
  const char* ip = v.wifi && v.ip[0] ? v.ip : "--";
  c.text(Rect{8, 60, 304, 38}, strlen(ip) * font_char_width(Font::Large) <= 304 ? Font::Large : Font::Medium,
         Align::Centre, v.wifi ? kText : kDim, ip);

  Rect trainer{4, 106, 312, 54};
  Colour dot = v.trainer.state == TL_READY ? kGood : v.trainer.state == TL_RELEASED ? kFaint : kWarn;
  status_row(c, trainer, dot, "Trainer", state_name(v.trainer.state), kText);
  const char* second = v.trainer.state == TL_SCANNING   ? "Pedal to wake it"
                       : v.trainer.state == TL_RELEASED ? "Hold to take it back"
                                                        : "";
  if (!second[0] && v.trainer.name[0]) {
    snprintf(buf, sizeof buf, "%.22s", v.trainer.name);
    second = buf;
  }
  if (second[0])
    c.text(Rect{104, 132, 204, 22}, Font::Small, Align::Left, kDim, second);

  Rect game{4, 164, 312, 32};
  if (v.game)
    snprintf(buf, sizeof buf, "%.22s", v.game_name[0] ? v.game_name : "Connected");
  else
    snprintf(buf, sizeof buf, "Waiting");
  status_row(c, game, v.game ? kGood : kFaint, "Game", buf, v.game ? kText : kDim);

  c.text(Rect{8, 208, 304, 24}, Font::Small, Align::Centre, kDim, "Hold anywhere for settings");
}

// No game yet: the whole screen is one big button that starts it on the
// Xbox, with Wi-Fi and the trainer in small type along the bottom.
void Ui::draw_launch(Canvas& c, const View& v) {
  const char* label = "Launch game";
  const char* sub = "Starts Trailhead on the Xbox";
  Colour fill = kGo;
  switch (v.launch) {
    case LaunchShow::Hidden:
    case LaunchShow::Ready: break;
    case LaunchShow::Starting:
      label = v.launch_step[0] ? v.launch_step : "Finding the Xbox";
      sub = "This can take a minute";
      fill = kFaint;
      break;
    case LaunchShow::Started: break;  // never here: Loading shows instead
    case LaunchShow::Failed:
      label = v.launch_error[0] ? v.launch_error : "Didn't start";
      sub = "Tap to try again";
      fill = kPauseCol;
      break;
  }
  c.round(kLaunchButton, kRadius, fill);
  draw_launch_text(c, label, sub);
  draw_bottom_status(c, v);
}

void Ui::draw_loading(Canvas& c, const View& v) {
  c.round(kLaunchButton, kRadius, kCard);
  draw_launch_text(c, "Loading...", v.game ? "Trailhead is getting ready" : "Trailhead is starting");
  draw_bottom_status(c, v);
}

void Ui::draw_launch_text(Canvas& c, const char* label, const char* sub) {
  Rect line1{(int16_t)(kLaunchButton.x + 8), (int16_t)(kLaunchButton.y + 52), (int16_t)(kLaunchButton.w - 16), 44};
  Font f = (int)strlen(label) * font_char_width(Font::Large) <= line1.w ? Font::Large : Font::Medium;
  c.text(line1, f, Align::Centre, kText, label);
  c.text(Rect{line1.x, (int16_t)(line1.y + 56), line1.w, 24}, Font::Small, Align::Centre, kText, sub);
}

// Wi-Fi and the trainer, small, under the Launch and Loading screens.
void Ui::draw_bottom_status(Canvas& c, const View& v) {
  char buf[64];
  if (v.wifi)
    snprintf(buf, sizeof buf, "Wi-Fi %.14s  %s", v.ssid, v.ip[0] ? v.ip : "");
  else
    snprintf(buf, sizeof buf, "Wi-Fi connecting...");
  c.circle(14, 202, 4, v.wifi ? kGood : kWarn);
  c.text(Rect{24, 192, 292, 20}, Font::Small, Align::Left, kDim, buf);
  snprintf(buf, sizeof buf, "Trainer: %s", state_name(v.trainer.state));
  c.circle(14, 224, 4, v.trainer.state == TL_READY ? kGood : v.trainer.state == TL_RELEASED ? kFaint : kWarn);
  c.text(Rect{24, 214, 292, 20}, Font::Small, Align::Left, kDim, buf);
}

void Ui::draw_ride(Canvas& c, const View& v, uint32_t now) {
  char buf[32];
  bool flash = now < flash_until_;
  bool shifted_up = flash && !flash_pause_ && flash_up_, shifted_down = flash && !flash_pause_ && !flash_up_;

  // The Pause button. Event 3 is sent either way; the game decides what it means when already paused.
  bool paused = v.has_display && v.display.screen == TL_SCREEN_PAUSED;
  c.round(kPause, kRadius, !v.game ? kPauseOff : (flash && flash_pause_) ? kText : paused ? kGood : kPauseCol);
  c.text(kPause, Font::Medium, Align::Centre, !v.game ? kDim : (flash && flash_pause_) ? kBack : kText,
         paused ? "Resume" : "Pause");

  // Top bar: the ride's clock, or who's listening.
  if (!v.game)
    snprintf(buf, sizeof buf, "No game");
  else if (paused)
    snprintf(buf, sizeof buf, "Paused");
  else if (v.has_display && v.display.screen != TL_SCREEN_MENU)
    fmt_time(buf, sizeof buf, v.display.elapsed_s);
  else
    snprintf(buf, sizeof buf, "%.12s", v.game_name[0] ? v.game_name : "Game");
  c.circle(kTopBar.x + kTopBar.w - 8, kTopBar.y + kTopBar.h / 2, 5, v.game ? kGood : kWarn);
  Rect bar{kTopBar.x, kTopBar.y, (int16_t)(kTopBar.w - 20), kTopBar.h};
  c.text(bar, (int)strlen(buf) * font_char_width(Font::Medium) <= bar.w ? Font::Medium : Font::Small, Align::Right,
         v.game ? kText : kWarn, buf);

  // Watts, biggest.
  c.round(kWatts, kRadius, kCard);
  number(buf, sizeof buf, v.has_power, v.power);
  c.text(Rect{kWatts.x, (int16_t)(kWatts.y + 8), kWatts.w, 76}, Font::Huge, Align::Centre,
         v.has_power ? kText : kDim, buf);
  c.text(Rect{kWatts.x, (int16_t)(kWatts.y + kWatts.h - 26), kWatts.w, 20}, Font::Small, Align::Centre, kDim,
         "watts, 3 s");

  // The gear the game reports, never one the screen guessed. The chevrons
  // show where to tap, and light up when a shift has been sent.
  bool gears = v.game && v.has_display && v.display.gear_count > 0;
  c.round(kGear, kRadius, flash && !flash_pause_ ? kCardLit : kCard);
  int gx = kGear.x + kGear.w / 2;
  chevron(c, gx, kGear.y + 11, 20, true, shifted_up ? kText : v.game ? kDim : kFaint);
  chevron(c, gx, kGear.y + kGear.h - 11, 20, false, shifted_down ? kText : v.game ? kDim : kFaint);
  number(buf, sizeof buf, gears, v.display.gear);
  c.text(Rect{kGear.x, (int16_t)(kGear.y + 16), kGear.w, 68}, Font::Huge, Align::Centre, gears ? kGearCol : kDim,
         buf);
  if (gears)
    snprintf(buf, sizeof buf, "of %d", v.display.gear_count);
  else
    snprintf(buf, sizeof buf, "gear");
  c.text(Rect{kGear.x, (int16_t)(kGear.y + 82), kGear.w, 16}, Font::Small, Align::Centre, kDim, buf);

  number(buf, sizeof buf, v.has_cadence, v.cadence);
  stat(c, kCadence, value_box(kCadence), v.has_cadence, buf, "rpm");

  // Heart rate, with a heart that beats in time when there is one.
  number(buf, sizeof buf, v.has_hr, v.hr);
  Rect hv = value_box(kHr);
  stat(c, kHr, Rect{(int16_t)(hv.x + 30), hv.y, (int16_t)(hv.w - 32), hv.h}, v.has_hr, buf, "bpm");
  bool beat = v.has_hr && v.hr > 0 && now % (60000u / (unsigned)v.hr) < 180;
  heart(c, kHr.x + 18, kHr.y + 22, beat ? 11 : 9, v.has_hr ? kHeart : kFaint);

  // The third number depends on the game's mode.
  if (v.has_display && v.display.screen != TL_SCREEN_MENU) {
    if (v.display.mode == TL_MODE_ERG) {
      number(buf, sizeof buf, true, v.display.target_watts);
      stat(c, kExtra, value_box(kExtra), true, buf, "target W");
    } else {
      int t = v.display.grade_tenths;
      snprintf(buf, sizeof buf, "%s%d.%d", t < 0 ? "-" : "", abs_i(t) / 10, abs_i(t) % 10);
      stat(c, kExtra, value_box(kExtra), true, buf, "grade %");
    }
  } else {
    stat(c, kExtra, value_box(kExtra), false, "--", "grade %");
  }
}

// The first page of Settings when the Xbox is set up: one big red button
// that turns it off (tap twice), Back, and the way to the other settings.
void Ui::draw_power(Canvas& c, const View& v) {
  c.round(kPowerOff, kRadius, xbox_armed_ ? kText : kPauseCol);
  Colour ink = xbox_armed_ ? kPauseCol : kText;
  // A power symbol: a ring with a bar through its top.
  int cx = kPowerOff.x + kPowerOff.w / 2, cy = kPowerOff.y + 52;
  c.circle(cx, cy, 26, ink);
  c.circle(cx, cy, 19, xbox_armed_ ? kText : kPauseCol);
  c.fill(Rect{(int16_t)(cx - 9), (int16_t)(cy - 34), 18, 30}, xbox_armed_ ? kText : kPauseCol);
  c.fill(Rect{(int16_t)(cx - 3), (int16_t)(cy - 32), 6, 30}, ink);
  const char* label = xbox_armed_ ? "Tap again to turn off" : v.xbox_note[0] ? v.xbox_note : "Turn off Xbox";
  Rect line{(int16_t)(kPowerOff.x + 8), (int16_t)(kPowerOff.y + 98), (int16_t)(kPowerOff.w - 16), 44};
  c.text(line, (int)strlen(label) * font_char_width(Font::Large) <= line.w ? Font::Large : Font::Medium, Align::Centre,
         ink, label);
  c.text(Rect{line.x, (int16_t)(line.y + 44), line.w, 22}, Font::Small, Align::Centre, ink,
         "The bridge turns off too");
  c.round(kPowerBack, kRadius, kFaint);
  c.text(kPowerBack, Font::Medium, Align::Centre, kText, "Back");
  c.round(kPowerMore, kRadius, kCard);
  c.text(kPowerMore, Font::Medium, Align::Centre, kText, "Settings >");
}

void Ui::draw_settings(Canvas& c, const View& v) {
  if (v.launch != LaunchShow::Hidden && power_page_) return draw_power(c, v);
  char buf[48];
  const char* labels[kSettingsRows];
  labels[kRowRelease] = v.trainer.state == TL_RELEASED ? "Take trainer back" : "Release trainer";
  labels[kRowForget] = forget_armed_ ? "Tap again to forget" : "Forget trainer";
  snprintf(buf, sizeof buf, "Brightness %d of %d", v.brightness + 1, kBrightnessLevels);
  labels[kRowBrightness] = buf;
  labels[kRowWifi] = "Wi-Fi setup (to come)";
  labels[kRowBack] = "Back";
  for (int i = 0; i < kSettingsRows; i++) {
    Rect r = settings_row(i);
    c.round(r, kRadius, i == kRowForget && forget_armed_ ? kPauseCol : i == kRowBack ? kFaint : kCard);
    c.text(r, Font::Medium, Align::Centre, i == kRowWifi ? kDim : kText, labels[i]);
  }
}

}  // namespace bridge

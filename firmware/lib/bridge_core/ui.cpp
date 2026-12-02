#include "ui.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace bridge {

namespace {
const Colour kBack = 0x000000, kText = 0xFFFFFF, kDim = 0x808080, kFaint = 0x303030, kGearCol = 0xFFB000,
             kFlash = 0x1E3A6E, kPauseCol = 0x8C2A2A, kButton = 0x202830, kWarn = 0xC06000;

int abs_i(int v) { return v < 0 ? -v : v; }

void fmt_time(char* out, size_t n, uint32_t s) {
  if (s >= 3600)
    snprintf(out, n, "%u:%02u:%02u", (unsigned)(s / 3600), (unsigned)(s / 60 % 60), (unsigned)(s % 60));
  else
    snprintf(out, n, "%u:%02u", (unsigned)(s / 60), (unsigned)(s % 60));
}

// A number with a small label under it.
void stat(Canvas& c, Rect r, bool have, int value, const char* unit) {
  char buf[16];
  if (have)
    snprintf(buf, sizeof buf, "%d", value);
  else
    snprintf(buf, sizeof buf, "--");
  c.text(Rect{r.x, r.y, r.w, (int16_t)(r.h - 20)}, Font::Large, Align::Centre, have ? kText : kDim, buf);
  c.text(Rect{r.x, (int16_t)(r.y + r.h - 22), r.w, 20}, Font::Small, Align::Centre, kDim, unit);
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
  else if (!moved_)
    g.kind = Gesture::Tap;
  return g;
}

// ---------------------------------------------------------------- the screen

Ui::Screen Ui::screen(const View& v) const {
  if (settings_) return Screen::Settings;
  return v.trainer.state == TL_READY ? Screen::Ride : Screen::Status;
}

Action Ui::handle(const Gesture& g, const View& v, uint32_t now) {
  if (settings_ && now - settings_at_ > kSettingsIdleMs) settings_ = false;
  if (g.kind == Gesture::None) return Action::None;

  if (settings_) {
    settings_at_ = now;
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
    forget_armed_ = false;
    return Action::None;
  }
  if (screen(v) != Screen::Ride || !v.game) return Action::None;  // nobody to tell

  Action a = Action::None;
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
  c.fill(Rect{0, 0, kScreenW, kScreenH}, kBack);
  switch (screen(v)) {
    case Screen::Status: draw_status(c, v); break;
    case Screen::Ride: draw_ride(c, v, now); break;
    case Screen::Settings: draw_settings(c, v); break;
  }
}

void Ui::draw_status(Canvas& c, const View& v) {
  char buf[64];
  c.text(Rect{8, 4, 304, 28}, Font::Medium, Align::Left, kText, "Trainer bridge");

  c.text(Rect{8, 40, 80, 24}, Font::Small, Align::Left, kDim, "Wi-Fi");
  if (v.wifi)
    snprintf(buf, sizeof buf, "%.24s", v.ssid);
  else
    snprintf(buf, sizeof buf, "Connecting...");
  c.text(Rect{88, 40, 224, 24}, Font::Small, Align::Left, v.wifi ? kText : kWarn, buf);
  // The address is big: a rider may need to type it into the game.
  const char* ip = v.wifi && v.ip[0] ? v.ip : "--";
  c.text(Rect{8, 66, 304, 40}, strlen(ip) * font_char_width(Font::Large) <= 304 ? Font::Large : Font::Medium,
         Align::Centre, v.wifi ? kText : kDim, ip);

  c.text(Rect{8, 116, 80, 24}, Font::Small, Align::Left, kDim, "Trainer");
  c.text(Rect{88, 116, 224, 24}, Font::Small, Align::Left, kText, state_name(v.trainer.state));
  if (v.trainer.state == TL_SCANNING) {
    c.text(Rect{88, 140, 224, 20}, Font::Small, Align::Left, kDim, "Pedal to wake it");
  } else if (v.trainer.name[0]) {
    snprintf(buf, sizeof buf, "%.24s", v.trainer.name);
    c.text(Rect{88, 140, 224, 20}, Font::Small, Align::Left, kDim, buf);
  }

  c.text(Rect{8, 164, 80, 24}, Font::Small, Align::Left, kDim, "Game");
  if (v.game)
    snprintf(buf, sizeof buf, "%.24s", v.game_name[0] ? v.game_name : "Connected");
  else
    snprintf(buf, sizeof buf, "Waiting");
  c.text(Rect{88, 164, 224, 24}, Font::Small, Align::Left, v.game ? kText : kDim, buf);

  c.text(Rect{8, 212, 304, 24}, Font::Small, Align::Centre, kDim, "Hold anywhere for settings");
}

void Ui::draw_ride(Canvas& c, const View& v, uint32_t now) {
  char buf[32];
  bool flash = now < flash_until_;
  if (flash && !flash_pause_)
    c.fill(flash_up_ ? Rect{0, 0, kScreenW, kScreenH / 2} : Rect{0, kScreenH / 2, kScreenW, kScreenH / 2}, kFlash);

  // The Pause button. Event 3 is sent either way; the game decides what it means when already paused.
  bool paused = v.has_display && v.display.screen == TL_SCREEN_PAUSED;
  Colour pc = !v.game ? kFaint : (flash && flash_pause_) ? kText : kPauseCol;
  c.fill(kPause, pc);
  c.text(kPause, Font::Medium, Align::Centre, v.game ? kText : kDim, paused ? "Resume" : "Pause");

  // Top bar: who's listening, and the time.
  if (!v.game)
    snprintf(buf, sizeof buf, "No game");
  else if (v.has_display && v.display.screen != TL_SCREEN_MENU)
    fmt_time(buf, sizeof buf, v.display.elapsed_s);
  else
    snprintf(buf, sizeof buf, "%.14s", v.game_name[0] ? v.game_name : "Game");
  c.text(kTopBar, Font::Medium, Align::Right, v.game ? kText : kWarn, buf);

  // Watts, biggest.
  if (v.has_power)
    snprintf(buf, sizeof buf, "%d", v.power);
  else
    snprintf(buf, sizeof buf, "--");
  c.text(Rect{kWatts.x, kWatts.y, kWatts.w, (int16_t)(kWatts.h - 22)}, Font::Huge, Align::Centre,
         v.has_power ? kText : kDim, buf);
  c.text(Rect{kWatts.x, (int16_t)(kWatts.y + kWatts.h - 22), kWatts.w, 20}, Font::Small, Align::Centre, kDim,
         "watts (3 s)");

  // The gear the game reports, never one the screen guessed.
  c.frame(kGear, kFaint);
  bool gears = v.game && v.has_display && v.display.gear_count > 0;
  c.text(Rect{kGear.x, (int16_t)(kGear.y + 4), kGear.w, 18}, Font::Small, Align::Centre, kDim, "gear");
  if (gears)
    snprintf(buf, sizeof buf, "%d", v.display.gear);
  else
    snprintf(buf, sizeof buf, "--");
  c.text(Rect{kGear.x, (int16_t)(kGear.y + 22), kGear.w, 72}, Font::Huge, Align::Centre, gears ? kGearCol : kDim,
         buf);
  if (gears) {
    snprintf(buf, sizeof buf, "of %d", v.display.gear_count);
    c.text(Rect{kGear.x, (int16_t)(kGear.y + kGear.h - 26), kGear.w, 20}, Font::Small, Align::Centre, kDim, buf);
  }

  stat(c, kCadence, v.has_cadence, v.cadence, "rpm");
  stat(c, kHr, v.has_hr, v.hr, "bpm");

  // The third number depends on the game's mode.
  if (v.has_display && v.display.screen != TL_SCREEN_MENU) {
    if (v.display.mode == TL_MODE_ERG) {
      stat(c, kExtra, true, v.display.target_watts, "target W");
    } else {
      int t = v.display.grade_tenths;
      snprintf(buf, sizeof buf, "%s%d.%d", t < 0 ? "-" : "", abs_i(t) / 10, abs_i(t) % 10);
      Font f = strlen(buf) * font_char_width(Font::Large) <= (size_t)kExtra.w ? Font::Large : Font::Medium;
      c.text(Rect{kExtra.x, kExtra.y, kExtra.w, (int16_t)(kExtra.h - 20)}, f, Align::Centre, kText, buf);
      c.text(Rect{kExtra.x, (int16_t)(kExtra.y + kExtra.h - 22), kExtra.w, 20}, Font::Small, Align::Centre, kDim,
             "grade %");
    }
  } else {
    stat(c, kExtra, false, 0, "grade %");
  }
}

void Ui::draw_settings(Canvas& c, const View& v) {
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
    c.fill(r, i == kRowForget && forget_armed_ ? kPauseCol : kButton);
    c.text(r, Font::Medium, Align::Centre, i == kRowWifi ? kDim : kText, labels[i]);
  }
}

}  // namespace bridge

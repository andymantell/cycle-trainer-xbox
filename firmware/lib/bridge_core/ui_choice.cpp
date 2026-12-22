// Which way to go: the game's CHOICE (protocol/SPEC.md) as two big arrows,
// drawn in the ride screen's place while the choice is open.
#include <stdio.h>
#include <string.h>

#include <initializer_list>

#include "ui.h"
#include "ui_style.h"

namespace bridge {
namespace {

void arrow(Canvas& c, int cx, int cy, bool left, Colour col) {
  const int half = 60, head = 58, tall = 46, shaft = 18;  // half the length, the head's length, half its height, half the shaft's
  const int d = left ? -1 : 1;
  c.triangle(cx + d * half, cy, cx + d * (half - head), cy - tall, cx + d * (half - head), cy + tall, col);
  const int from = left ? cx - half + head - 1 : cx - half;  // (one pixel under the head, so no gap shows)
  c.fill(Rect{(int16_t)from, (int16_t)(cy - shaft), (int16_t)(2 * half - head + 1), (int16_t)(2 * shaft)}, col);
}

int width(const char* s, Font f) { return (int)strlen(s) * font_char_width(f); }

// Where to break s in two so that both halves fit in w: the space that
// leaves them nearest in length. -1 if there is none.
int break_at(const char* s, Font f, int w) {
  int best = -1, uneven = 1000;
  const int n = (int)strlen(s), most = w / font_char_width(f);
  for (int i = 1; i < n - 1; i++) {
    if (s[i] != ' ' || i > most || n - i - 1 > most) continue;
    const int d = i > n - i - 1 ? i - (n - i - 1) : n - i - 1 - i;
    if (d < uneven) uneven = d, best = i;
  }
  return best;
}

// A label in as big a font as fits, on two lines if it must be; cut only
// if even the small one won't do.
void label(Canvas& c, Rect box, Colour col, const char* s) {
  char buf[TL_MAX_STRING + 1];
  for (Font f : {Font::Medium, Font::Small}) {
    if (width(s, f) <= box.w) return c.text(box, f, Align::Centre, col, s);
    const int cut = break_at(s, f, box.w);
    if (cut < 0) continue;
    const int16_t h = (int16_t)(box.h / 2);
    snprintf(buf, sizeof buf, "%.*s", cut, s);
    c.text(Rect{box.x, box.y, box.w, h}, f, Align::Centre, col, buf);
    c.text(Rect{box.x, (int16_t)(box.y + h), box.w, h}, f, Align::Centre, col, s + cut + 1);
    return;
  }
  snprintf(buf, sizeof buf, "%.*s", box.w / font_char_width(Font::Small), s);
  c.text(box, Font::Small, Align::Centre, col, buf);
}

}  // namespace

// The arrows coming up, going, or changing to another choice's.
void Ui::sync_choice(const View& v, uint32_t now) {
  const bool up = screen(v) == Screen::Choice;
  if (up == choice_seen_ && (!up || v.choice->id == choice_id_)) return;
  choice_seen_ = up;
  if (up) choice_id_ = v.choice->id;
  choice_moved_ = true;
  choice_at_ = now;
  choice_tapped_ = TL_SIDE_NONE;
}

Action Ui::handle_choice(const Gesture& g, const View& v, uint32_t now) {
  (void)v;
  uint8_t side = TL_SIDE_NONE;
  switch (g.kind) {
    case Gesture::SwipeUp: return Action::ShiftUp;  // the gears still work
    case Gesture::SwipeDown: return Action::ShiftDown;
    case Gesture::SwipeLeft: side = TL_SIDE_LEFT; break;
    case Gesture::SwipeRight: side = TL_SIDE_RIGHT; break;
    case Gesture::Tap:
      if (kPause.contains(g.x, g.y)) {
        flash_until_ = now + kFlashMs;
        flash_pause_ = true;
        choice_tapped_ = TL_SIDE_NONE;
        return Action::Pause;
      }
      if (g.y < kChoiceLeft.y || now - choice_at_ < kChoiceGraceMs) return Action::None;
      side = g.x < kScreenW / 2 ? TL_SIDE_LEFT : TL_SIDE_RIGHT;
      break;
    default: return Action::None;
  }
  choice_tapped_ = side;
  flash_until_ = now + kFlashMs;
  flash_pause_ = false;
  return side == TL_SIDE_LEFT ? Action::PickLeft : Action::PickRight;
}

void Ui::draw_choice(Canvas& c, const View& v, uint32_t now) {
  const tl_choice& ch = *v.choice;
  const bool flash = now < flash_until_;
  const bool pausing = flash && flash_pause_;
  c.round(kPause, kRadius, pausing ? kText : kPauseCol);
  c.text(kPause, Font::Medium, Align::Centre, pausing ? kBack : kText, "Pause");
  label(c, kChoiceTitle, kText, ch.title);

  // The way the rider is going is lit; the other is there for the asking.
  const bool dip = now - choice_at_ < kChoicePulseMs && (now - choice_at_) / 300 % 2 == 1;
  for (uint8_t side : {(uint8_t)TL_SIDE_LEFT, (uint8_t)TL_SIDE_RIGHT}) {
    const Rect r = side == TL_SIDE_LEFT ? kChoiceLeft : kChoiceRight;
    const bool tapped = flash && choice_tapped_ == side, going = ch.current == side;
    c.round(r, kRadius, tapped ? kText : going ? kSelected : kCard);
    arrow(c, r.x + r.w / 2, r.y + 56, side == TL_SIDE_LEFT, tapped ? kBack : dip ? kDim : going ? kText : kGearCol);
    label(c, Rect{(int16_t)(r.x + 2), (int16_t)(r.y + 108), (int16_t)(r.w - 4), 48}, tapped ? kBack : kText,
          side == TL_SIDE_LEFT ? ch.left : ch.right);
  }

  char buf[24];
  const int16_t third = (int16_t)(kChoiceStats.w / 3);
  auto cell = [&](int i, Colour col) {
    c.text(Rect{(int16_t)(kChoiceStats.x + i * third), kChoiceStats.y, third, kChoiceStats.h}, Font::Small, Align::Centre, col, buf);
  };
  if (v.has_power) snprintf(buf, sizeof buf, "%d W", v.power);
  else snprintf(buf, sizeof buf, "-- W");
  cell(0, v.has_power ? kText : kDim);
  if (v.display.gear_count > 0) {
    snprintf(buf, sizeof buf, "Gear %d", v.display.gear);
    cell(1, kGearCol);
  }
  if (v.has_cadence) snprintf(buf, sizeof buf, "%d rpm", v.cadence);
  else snprintf(buf, sizeof buf, "-- rpm");
  cell(2, v.has_cadence ? kText : kDim);
}

}  // namespace bridge

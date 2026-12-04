// The game's menu on the handlebar screen (protocol/SPEC.md, MENU). The
// game owns the menu: this draws what it sent and reports what was
// touched. The only state kept here is how far a list is scrolled and
// which card is on show.
#include <stdio.h>
#include <string.h>

#include "ui.h"
#include "ui_style.h"

namespace bridge {

namespace {

enum Pressed { kPressedBack = -1, kPressedButton = -2, kPressedLess = -3, kPressedMore = -4, kPressedNothing = -100 };

int fits(Font f, int width) { return (width - 4) / font_char_width(f); }  // characters, by the rough estimate

// Draws s in the bigger font if it fits the box, else the smaller, cut
// short with ".." if it is too long even for that.
void fit_text(Canvas& c, Rect box, Align a, Colour col, const char* s, Font big, Font small) {
  size_t n = strlen(s);
  Font f = (int)n <= fits(big, box.w) ? big : small;
  if (f == Font::Medium && small == Font::Medium && (int)n > fits(f, box.w)) f = Font::Small;  // a third step down
  char buf[TL_MAX_STRING + 1];
  int room = fits(f, box.w);
  if ((int)n > room && room >= 3) {
    snprintf(buf, sizeof buf, "%.*s..", room - 2, s);
    s = buf;
  }
  c.text(box, f, a, col, s);
}

void arrow(Canvas& c, Rect r, bool left, Colour col) {
  int cx = r.x + r.w / 2, cy = r.y + r.h / 2, s = 9;
  if (left)
    c.triangle(cx + s / 2, cy - s, cx + s / 2, cy + s, cx - s, cy, col);
  else
    c.triangle(cx - s / 2, cy - s, cx - s / 2, cy + s, cx + s, cy, col);
}

int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

}  // namespace

// Lines the scroll and the card up with the menu: a new menu starts at
// its selection, and when the game moves the selection (a gamepad at the
// TV, say) the screen follows.
void Ui::sync_menu(const tl_menu& m) {
  bool fresh = !menu_seen_ || m.id != menu_id_;
  if (fresh || m.selected != menu_selected_) {
    int sel = m.selected < m.count ? m.selected : -1;
    if (fresh) scroll_ = 0;
    if (fresh) card_ = 0;
    if (sel >= 0) {
      card_ = sel;
      int rows = kListRows;
      if (sel < scroll_) scroll_ = sel;
      if (sel >= scroll_ + rows) scroll_ = sel - rows + 1;
    }
    if (fresh) pressed_ = kPressedNothing;
  }
  menu_seen_ = true;
  menu_id_ = m.id;
  menu_selected_ = m.selected;
  int rows = kListRows;
  scroll_ = clamp(scroll_, 0, m.count > rows ? m.count - rows : 0);
  card_ = clamp(card_, 0, m.count ? m.count - 1 : 0);
}

Action Ui::pressed(int what, Action a, uint8_t value, uint32_t now) {
  pressed_ = what;
  pressed_until_ = now + kFlashMs;
  value_ = value;
  return a;
}

Action Ui::handle_menu(const Gesture& g, const View& v, uint32_t now) {
  const tl_menu& m = *v.menu;
  sync_menu(m);
  bool tap = g.kind == Gesture::Tap;

  if (tap && (m.flags & TL_MENU_HAS_BACK) && kMenuBack.contains(g.x, g.y))
    return pressed(kPressedBack, Action::MenuBack, 0, now);
  bool on_button = tap && menu_has_button(m) && kMenuButton.contains(g.x, g.y);
  if (on_button && m.layout != TL_MENU_CARDS) return pressed(kPressedButton, Action::MenuAction, 0, now);

  switch (m.layout) {
    case TL_MENU_LIST: {
      int rows = kListRows;
      int last = m.count > rows ? m.count - rows : 0;
      if (g.kind == Gesture::SwipeUp) scroll_ = clamp(scroll_ + rows, 0, last);
      if (g.kind == Gesture::SwipeDown) scroll_ = clamp(scroll_ - rows, 0, last);
      if (!tap) break;
      for (int k = 0; k < rows && scroll_ + k < m.count; k++)
        if (list_row(m, k).contains(g.x, g.y))
          return pressed(scroll_ + k, Action::MenuChoose, (uint8_t)(scroll_ + k), now);
      break;
    }
    case TL_MENU_CARDS: {
      if (!m.count) break;
      // A swipe pushes the TV's highlight the way the finger goes: the cards
      // there sit in a row, so right is the next one. (Swiping left for next,
      // as a phone's carousel does, felt backwards watching the TV.)
      int to = card_;
      if (g.kind == Gesture::SwipeRight || (tap && kCardNext.contains(g.x, g.y))) to = card_ + 1;
      if (g.kind == Gesture::SwipeLeft || (tap && kCardPrev.contains(g.x, g.y))) to = card_ - 1;
      to = clamp(to, 0, m.count - 1);
      if (to != card_) {  // tell the game, so the TV can follow
        card_ = to;
        value_ = (uint8_t)card_;
        return Action::MenuFocus;
      }
      if (on_button || (tap && kCardBody.contains(g.x, g.y)))
        return pressed(kPressedButton, Action::MenuChoose, (uint8_t)card_, now);
      break;
    }
    case TL_MENU_VALUE:
      if (tap && kValueLess.contains(g.x, g.y)) return pressed(kPressedLess, Action::MenuLess, 0, now);
      if (tap && kValueMore.contains(g.x, g.y)) return pressed(kPressedMore, Action::MenuMore, 0, now);
      break;
    case TL_MENU_GRID:
      if (!tap) break;
      for (int i = 0; i < m.count && i < 4; i++)
        if (grid_tile(m, i).contains(g.x, g.y)) return pressed(i, Action::MenuChoose, (uint8_t)i, now);
      break;
    default:  // none, summary, or a layout from a later version: only Back and the button
      break;
  }
  return Action::None;
}

void Ui::draw_menu(Canvas& c, const View& v, uint32_t now) {
  const tl_menu& m = *v.menu;
  sync_menu(m);
  int lit = now < pressed_until_ ? pressed_ : kPressedNothing;
  bool back = (m.flags & TL_MENU_HAS_BACK) != 0;

  // Header: Back, the title, and a dot for the trainer (the Status screen
  // is hidden behind the menu, so this is where a sleeping trainer shows).
  if (back) {
    c.round(kMenuBack, kRadius, lit == kPressedBack ? kDim : kFaint);
    arrow(c, Rect{kMenuBack.x, kMenuBack.y, 30, kMenuBack.h}, true, kText);
    c.text(Rect{(int16_t)(kMenuBack.x + 26), kMenuBack.y, (int16_t)(kMenuBack.w - 28), kMenuBack.h}, Font::Small,
           Align::Left, kText, "Back");
  }
  // A note (layout none) shows its title in the middle instead.
  bool note = m.layout == TL_MENU_NONE && m.title[0];
  Rect title{(int16_t)(back ? 84 : 8), 4, (int16_t)(back ? 208 : 284), 36};
  if (!note) fit_text(c, title, Align::Left, kText, m.title, Font::Medium, Font::Small);
  c.circle(306, 22, 5,
           v.trainer.state == TL_READY ? kGood : v.trainer.state == TL_RELEASED ? kFaint : kWarn);

  bool button = menu_has_button(m);
  if (button) {
    c.round(kMenuButton, 10, lit == kPressedButton ? kText : kGo);
    fit_text(c, kMenuButton, Align::Centre, lit == kPressedButton ? kBack : kText,
             m.action[0] ? m.action : "Select", Font::Large, Font::Medium);
  }

  switch (m.layout) {
    case TL_MENU_LIST: {
      int rows = kListRows;
      for (int k = 0; k < rows && scroll_ + k < m.count; k++) {
        int i = scroll_ + k;
        Rect r = list_row(m, k);
        bool sel = i == m.selected;
        c.round(r, kRadius, lit == i ? kCardLit : sel ? kSelected : kCard);
        const tl_menu_item& it = m.items[i];
        int16_t x = (int16_t)(r.x + 10), w = (int16_t)(r.w - 20);
        if (!it.detail[0]) {
          fit_text(c, Rect{x, r.y, w, r.h}, Align::Left, kText, it.label, Font::Medium, Font::Small);
        } else if (button) {  // one line: the setting, and its value on the right
          fit_text(c, Rect{x, r.y, 150, r.h}, Align::Left, kText, it.label, Font::Medium, Font::Small);
          fit_text(c, Rect{(int16_t)(x + 154), r.y, (int16_t)(w - 154), r.h}, Align::Right, sel ? kText : kDim,
                   it.detail, Font::Small, Font::Small);
        } else {
          fit_text(c, Rect{x, (int16_t)(r.y + 4), w, 30}, Align::Left, kText, it.label, Font::Medium, Font::Small);
          fit_text(c, Rect{x, (int16_t)(r.y + 32), w, 20}, Align::Left, sel ? kText : kDim, it.detail, Font::Small,
                   Font::Small);
        }
      }
      if (m.count > rows) {  // where this page is in the list
        int track = rows * list_pitch(m) - 4;
        int thumb = track * rows / m.count;
        if (thumb < 16) thumb = 16;
        int at = (track - thumb) * scroll_ / (m.count - rows);
        c.round(Rect{306, 46, 8, (int16_t)track}, 4, kCard);
        c.round(Rect{306, (int16_t)(46 + at), 8, (int16_t)thumb}, 4, kDim);
      }
      break;
    }
    case TL_MENU_CARDS: {
      c.round(kCardBody, 10, kCard);
      c.round(kCardPrev, kRadius, kCard);
      c.round(kCardNext, kRadius, kCard);
      arrow(c, kCardPrev, true, card_ > 0 ? kText : kFaint);
      arrow(c, kCardNext, false, card_ + 1 < m.count ? kText : kFaint);
      if (!m.count) break;
      const tl_menu_item& it = m.items[card_];
      Rect inner{(int16_t)(kCardBody.x + 6), kCardBody.y, (int16_t)(kCardBody.w - 12), kCardBody.h};
      if (it.detail[0]) {
        fit_text(c, Rect{inner.x, (int16_t)(inner.y + 22), inner.w, 40}, Align::Centre, kText, it.label, Font::Large,
                 Font::Medium);
        fit_text(c, Rect{inner.x, (int16_t)(inner.y + 66), inner.w, 24}, Align::Centre, kDim, it.detail, Font::Small,
                 Font::Small);
      } else {
        fit_text(c, Rect{inner.x, (int16_t)(inner.y + 10), inner.w, 90}, Align::Centre, kText, it.label, Font::Large,
                 Font::Medium);
      }
      // One dot per card, the one on show bigger.
      int gap = m.count > 1 ? (kCardBody.w - 40) / (m.count - 1) : 0;
      if (gap > 12) gap = 12;
      int x0 = kCardBody.x + kCardBody.w / 2 - gap * (m.count - 1) / 2;
      for (int i = 0; i < m.count; i++)
        c.circle(x0 + i * gap, kCardBody.y + kCardBody.h - 14, i == card_ ? 4 : 2, i == card_ ? kText : kDim);
      break;
    }
    case TL_MENU_VALUE: {
      c.round(kValueLess, 10, lit == kPressedLess ? kCardLit : kCard);
      c.round(kValueMore, 10, lit == kPressedMore ? kCardLit : kCard);
      // Minus and plus drawn as bars, so they don't depend on a font's glyphs.
      int ly = kValueLess.y + kValueLess.h / 2, lx = kValueLess.x + kValueLess.w / 2;
      c.round(Rect{(int16_t)(lx - 18), (int16_t)(ly - 4), 36, 8}, 3, kText);
      int px = kValueMore.x + kValueMore.w / 2;
      c.round(Rect{(int16_t)(px - 18), (int16_t)(ly - 4), 36, 8}, 3, kText);
      c.round(Rect{(int16_t)(px - 4), (int16_t)(ly - 18), 8, 36}, 3, kText);
      if (!m.count) break;
      const tl_menu_item& it = m.items[0];
      Rect value{92, 52, 136, 84};
      Font big = (int)strlen(it.label) <= fits(Font::Huge, value.w) ? Font::Huge : Font::Large;
      fit_text(c, value, Align::Centre, kGearCol, it.label, big, Font::Medium);
      fit_text(c, Rect{92, 138, 136, 26}, Align::Centre, kDim, it.detail, Font::Medium, Font::Small);
      break;
    }
    case TL_MENU_SUMMARY: {
      int rows = summary_rows(m);
      for (int i = 0; i < rows && i < m.count; i++) {
        Rect r = summary_row(i);
        c.round(r, kRadius, kCard);
        fit_text(c, Rect{(int16_t)(r.x + 10), r.y, 92, r.h}, Align::Left, kDim, m.items[i].label, Font::Small,
                 Font::Small);
        fit_text(c, Rect{(int16_t)(r.x + 104), r.y, (int16_t)(r.w - 112), r.h}, Align::Left, kText,
                 m.items[i].detail, Font::Small, Font::Small);
      }
      break;
    }
    case TL_MENU_GRID:
      for (int i = 0; i < m.count && i < 4; i++) {
        Rect r = grid_tile(m, i);
        bool sel = i == m.selected;
        c.round(r, 10, lit == i ? kCardLit : sel ? kSelected : kCard);
        const tl_menu_item& it = m.items[i];
        if (it.detail[0] && r.h >= 60) {
          fit_text(c, Rect{r.x, (int16_t)(r.y + r.h / 2 - 28), r.w, 30}, Align::Centre, kText, it.label, Font::Medium,
                   Font::Small);
          fit_text(c, Rect{r.x, (int16_t)(r.y + r.h / 2 + 4), r.w, 20}, Align::Centre, sel ? kText : kDim, it.detail,
                   Font::Small, Font::Small);
        } else {
          fit_text(c, r, Align::Centre, kText, it.label, Font::Medium, Font::Small);
        }
      }
      break;
    case TL_MENU_NONE:
      if (note) {  // the game is busy, say: "Loading..."
        fit_text(c, Rect{8, 96, 304, 40}, Align::Centre, kText, m.title, Font::Large, Font::Medium);
        break;
      }
      [[fallthrough]];
    default:  // a layout this firmware doesn't know
      c.text(Rect{8, 90, 304, 30}, Font::Medium, Align::Centre, kText, "Menu is on the TV");
      c.text(Rect{8, 122, 304, 22}, Font::Small, Align::Centre, kDim, "Use the gamepad to choose");
      break;
  }
}

}  // namespace bridge

// The handlebar screen: what it shows and what a touch means, with no
// display library in it. Drawing goes through a Canvas (M5GFX on the
// ESP32, SVG on a PC), and touches come in as raw points that
// GestureReader turns into taps, swipes and long presses.
//
// Screens (docs/PLAN.md): Status until the trainer is ready, then Ride;
// Settings on a long press.
//
// Ride: tap the top half or swipe up to shift up, the bottom half or swipe
// down to shift down, the Pause button to pause. The gear shown is only
// ever the one the game reports in DISPLAY.
//
// Choice: in the ride's place while there are two ways to go (CHOICE), a
// big arrow for each. Tap a side, or swipe towards it.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "trainer_link.h"

namespace bridge {

constexpr int kScreenW = 320, kScreenH = 240;

struct Rect {
  int16_t x, y, w, h;
  bool contains(int px, int py) const { return px >= x && px < x + w && py >= y && py < y + h; }
};

// Nominal sizes; the ESP32 maps them to M5GFX fonts. Widths are a rough
// average per character, used to check that text fits its box.
enum class Font : uint8_t { Small, Medium, Large, Huge };
int font_height(Font f);
int font_char_width(Font f);
enum class Align : uint8_t { Left, Centre, Right };
using Colour = uint32_t;  // 0xRRGGBB

class Canvas {
 public:
  virtual ~Canvas() = default;
  virtual void fill(Rect r, Colour c) = 0;
  virtual void round(Rect r, int radius, Colour c) = 0;  // filled, with rounded corners
  virtual void circle(int cx, int cy, int r, Colour c) = 0;  // filled
  virtual void triangle(int x0, int y0, int x1, int y1, int x2, int y2, Colour c) = 0;  // filled
  // Text in a box, centred vertically, aligned horizontally.
  virtual void text(Rect box, Font f, Align a, Colour c, const char* s) = 0;
};

// ---------------------------------------------------------------- touch

struct Gesture {
  enum Kind : uint8_t { None, Tap, SwipeUp, SwipeDown, SwipeLeft, SwipeRight, LongPress } kind = None;
  int16_t x = 0, y = 0;  // where the finger went down
};

class GestureReader {
 public:
  static constexpr int kSlop = 15;          // px a tap may wander
  static constexpr int kSwipe = 40;         // px of mostly vertical travel for a swipe
  static constexpr uint32_t kLongMs = 700;  // a still press this long

  // Call every frame with the touch state. Returns a gesture when one ends
  // (or, for a long press, as soon as it has lasted long enough).
  Gesture update(bool down, int x, int y, uint32_t now);

 private:
  bool down_ = false, moved_ = false, long_ = false;
  int x0_ = 0, y0_ = 0, x_ = 0, y_ = 0;
  uint32_t t0_ = 0;
};

// ---------------------------------------------------------------- the screen

// The Launch button (xbox_portal.h), shown while no game is connected.
enum class LaunchShow : uint8_t { Hidden, Ready, Starting, Started, Failed };

// Everything the screen shows, gathered fresh each frame.
struct View {
  bool wifi = false;
  const char* ssid = "";
  const char* ip = "";  // dotted quad, or empty
  tl_bridge_state trainer{};
  bool game = false;  // a game has said hello
  const char* game_name = "";
  bool has_display = false;
  tl_display display{};
  bool has_menu = false;  // the game has sent a MENU and isn't riding
  const tl_menu* menu = nullptr;
  bool has_choice = false;  // the game has a CHOICE open
  const tl_choice* choice = nullptr;
  bool has_power = false, has_cadence = false, has_hr = false;
  int power = 0, cadence = 0, hr = 0;  // power is the 3-second mean
  uint8_t brightness = 2;              // 0 to kBrightnessLevels - 1
  LaunchShow launch = LaunchShow::Hidden;  // Hidden when the Xbox isn't set up in secrets.h
  const char* launch_error = "";           // why, when Failed
  const char* xbox_note = "";              // how turning the Xbox off went, for a few seconds
  const char* launch_step = "";            // what it's doing, when Starting: "Finding the Xbox" and so on
};

enum class Action : uint8_t {
  None,
  ShiftUp,
  ShiftDown,
  Pause,
  ReleaseTrainer,
  TakeTrainer,
  ForgetTrainer,
  Brightness,  // step to the next level
  // Answers to the game's menu. Ui::action_value() has the item index for
  // MenuChoose and MenuFocus.
  MenuBack,
  MenuChoose,
  MenuAction,
  MenuLess,
  MenuMore,
  MenuFocus,
  // Which way to go: answers to the game's choice.
  PickLeft,
  PickRight,
  LaunchGame,  // start the game on the Xbox
  XboxOff,     // turn the Xbox off
};

constexpr int kBrightnessLevels = 4;

class Ui {
 public:
  enum class Screen : uint8_t { Status, Ride, Settings, Menu, Launch, Loading, Choice };
  static constexpr uint32_t kSettingsIdleMs = 20000;  // Settings closes itself
  static constexpr uint32_t kFlashMs = 250;           // how long a shift lights up

  // A gesture, in the light of what is on screen. Returns what to do.
  Action handle(const Gesture& g, const View& v, uint32_t now);
  void draw(Canvas& c, const View& v, uint32_t now);
  // The start-up splash (the emblem, Trailhead, the line) until `until`.
  void show_splash(uint32_t until) { splash_until_ = until; }
  bool splashing(uint32_t now) const { return now < splash_until_; }
  Screen screen(const View& v) const;
  uint8_t action_value() const { return value_; }  // the item index of the last MenuChoose or MenuFocus

  // ---- layout, shared with the tests ----
  static constexpr Rect kPause{4, 4, 92, 40};
  // Choice: the Pause button where it always is, what's ahead beside it,
  // then the two arrows; the ride's numbers in a line below. Everything
  // under the top bar is one side's or the other's.
  static constexpr Rect kChoiceLeft{4, 48, 154, 160};
  static constexpr Rect kChoiceRight{162, 48, 154, 160};
  static constexpr Rect kChoiceTitle{100, 4, 216, 40};
  static constexpr Rect kChoiceStats{4, 210, 312, 28};
  static constexpr uint32_t kChoiceGraceMs = 500;   // a tap this soon after the arrows come or go was meant for what was there before
  static constexpr uint32_t kChoicePulseMs = 1800;  // the arrows flash this long as they come up
  // Launch: the whole screen starts the game; this is the button drawn on it.
  static constexpr Rect kLaunchButton{4, 4, 312, 182};
  static constexpr Rect kTopBar{100, 4, 216, 40};
  static constexpr Rect kWatts{4, 50, 204, 116};
  static constexpr Rect kGear{212, 50, 104, 116};
  static constexpr Rect kCadence{4, 170, 100, 66};
  static constexpr Rect kHr{108, 170, 100, 66};
  static constexpr Rect kExtra{212, 170, 104, 66};
  static constexpr int kSettingsRows = 5;
  static Rect settings_row(int i) { return Rect{8, (int16_t)(4 + i * 47), 304, 43}; }
  enum SettingsRow { kRowRelease, kRowForget, kRowBrightness, kRowWifi, kRowBack };
  // With the Xbox set up, a long press opens the power page first: a big
  // red Turn off Xbox (tap twice), Back, and Settings (or swipe) for the rows.
  static constexpr Rect kPowerOff{4, 4, 312, 170};
  static constexpr Rect kPowerBack{4, 180, 120, 56};
  static constexpr Rect kPowerMore{128, 180, 188, 56};
  bool power_page() const { return power_page_; }

  // The game's menu (protocol/SPEC.md, MENU). A header with Back and the
  // title, the layout's content, and a button along the bottom if the menu
  // has one (the cards layout always does: Select).
  static constexpr Rect kMenuBack{4, 4, 72, 36};
  static constexpr Rect kMenuButton{4, 180, 312, 56};
  static constexpr Rect kCardPrev{4, 46, 36, 128};
  static constexpr Rect kCardBody{44, 46, 232, 128};
  static constexpr Rect kCardNext{280, 46, 36, 128};
  static constexpr Rect kValueLess{4, 46, 84, 128};
  static constexpr Rect kValueMore{232, 46, 84, 128};
  static bool menu_has_button(const tl_menu& m) { return m.action[0] || m.layout == TL_MENU_CARDS; }
  // Three rows on screen at once: two lines each, or one line (label left,
  // detail right) when a button takes the bottom of the screen.
  static constexpr int kListRows = 3;
  static int list_pitch(const tl_menu& m) { return menu_has_button(m) ? 44 : 62; }
  static Rect list_row(const tl_menu& m, int slot) {
    int pitch = list_pitch(m);
    return Rect{4, (int16_t)(46 + slot * pitch), 296, (int16_t)(pitch - 4)};
  }
  static int summary_rows(const tl_menu& m) { return menu_has_button(m) ? 3 : 4; }
  static Rect summary_row(int i) { return Rect{4, (int16_t)(46 + i * 44), 312, 40}; }
  static Rect grid_tile(const tl_menu& m, int i) {
    int h = menu_has_button(m) ? 62 : 92;
    return Rect{(int16_t)(4 + (i % 2) * 158), (int16_t)(46 + (i / 2) * (h + 4)), 154, (int16_t)h};
  }
  int list_scroll() const { return scroll_; }  // the first row on screen
  int card_shown() const { return card_; }

 private:
  void draw_status(Canvas& c, const View& v);
  void draw_ride(Canvas& c, const View& v, uint32_t now);
  void draw_settings(Canvas& c, const View& v);
  void draw_power(Canvas& c, const View& v);
  void draw_launch(Canvas& c, const View& v);
  void draw_loading(Canvas& c, const View& v);
  static void draw_launch_text(Canvas& c, const char* label, const char* sub);
  static void draw_bottom_status(Canvas& c, const View& v);

  Action handle_choice(const Gesture& g, const View& v, uint32_t now);
  void draw_choice(Canvas& c, const View& v, uint32_t now);
  void sync_choice(const View& v, uint32_t now);
  bool choice_seen_ = false;     // the arrows are up
  uint8_t choice_id_ = 0;        // for this choice
  bool choice_moved_ = false;    // they have come or gone at least once:
  uint32_t choice_at_ = 0;       // when they last did
  uint8_t choice_tapped_ = 0;    // tl_side, lit until flash_until_

  void draw_splash(Canvas& c);
  uint32_t splash_until_ = 0;
  bool settings_ = false;
  uint32_t settings_at_ = 0;
  uint32_t flash_until_ = 0;
  bool flash_up_ = false;
  bool flash_pause_ = false;
  bool forget_armed_ = false;  // forget asks for a second tap
  bool xbox_armed_ = false;    // so does turning the Xbox off
  bool power_page_ = true;     // Settings shows the power page (when the Xbox is set up)

  Action handle_menu(const Gesture& g, const View& v, uint32_t now);
  void draw_menu(Canvas& c, const View& v, uint32_t now);
  void sync_menu(const tl_menu& m);
  Action pressed(int what, Action a, uint8_t value, uint32_t now);
  bool menu_seen_ = false;       // false until a menu is shown; reset when it goes
  uint8_t menu_id_ = 0;          // the menu the scroll and card belong to
  uint8_t menu_selected_ = 0xFF; // its selection when last seen
  int scroll_ = 0, card_ = 0;
  int pressed_ = -100;           // what was last touched (an item index, or a kPressed* code), to light it up
  uint32_t pressed_until_ = 0;
  uint8_t value_ = 0;
};

const char* state_name(uint8_t state);

// Trailhead's emblem: a dusty singletrack up a canyon slope at sunset, in a
// disc of radius r centred on (cx, cy). Drawn in columns (no clipping or
// gradients on the canvas). Its shapes follow docs/brand/emblem.svg.
void draw_emblem(Canvas& c, int cx, int cy, int r);

}  // namespace bridge

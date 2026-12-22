// On-screen numbers, the stage profile and passing messages, drawn over
// the finished frame; and the text helpers the menus share.
#pragma once
#include <string>
#include <vector>

#include "course.h"
#include "guidance.h"
#include "draw2d.h"
#include "ride.h"

// The look of every screen: a trail sign's lettering in chalk, straight on
// the scene, over soft dark bands at the top and bottom; no boxes. Yellow is
// for one thing at a time: where the rider is, or what's picked or asked for.
// Nothing a rider has to read is under 26 px on a 1080p screen (Microsoft's
// Xbox Accessibility Guideline 101 asks that of text at TV distance). Lay
// things out in 1080p pixels times screenK(), kMargin in from the sides.
extern const Color kChalk, kDim, kSun, kNight;  // words, quieter words, the marker, words on chalk or yellow
constexpr float kMargin = 72;
float screenK();
// For the readouts only a developer turns on (F1, --perf): smaller.
float hudK();

// The mid-workout guidance the HUD shows (see guidance.h), worked out in
// main each frame.
struct HudGuide {
  float power = -1;     // 3 s power, W; below zero: show the ride's own
  int zone = 0;         // powerZone; 0 none
  bool young = false;   // under 14: plain words, fewer numbers
  StepInfo step;        // structured workouts: time left, what's next
  bool cadenceHint = false;
  int hrZone = 0;       // heart rate zone (hr_zones.h); 0 none
};

class Hud {
 public:
  void load();
  void unload();
  void draw(const Course& c, const Ride& r, int stage, float difficulty = 1, float ftp = 0,
            const std::string& trainerNote = "", const HudGuide* guide = nullptr);
  // Against their best ride of this road: a line under the stage's name.
  void ghost(const std::string& s, bool ahead) const;
  // F1's frame-time panel (see frame_stats.h), one line each.
  void framePanel(const std::vector<std::string>& lines) const;
  void toast(const std::string& title, const std::string& sub, float secs = 5);
  static Color gradeColour(float grade);
  static Color zoneColour(int zone);
  static Color hrZoneColour(int zone);  // 1 grey, 2 blue, 3 green, 4 orange, 5 red
  bool toastShowing() const { return toastLeft_ > 0; }

  const Font& font() const { return font_; }
  // size: the letters' em, as in CSS; y: the top of a line that tall.
  void text(const std::string& s, float x, float y, float size, Color col, int align = 0) const;  // -1 right, 0 left, 1 centre
  // As text, with a soft dark halo so it reads on any scene (legible.h):
  // for words drawn straight on the ride, not on a panel.
  void textOnScene(const std::string& s, float x, float y, float size, Color col, int align = 0) const;
  // Centred words over a soft dark patch: for words in the middle of the
  // screen, away from the bands.
  void textOnPill(const std::string& s, float x, float y, float size, Color col = {245, 241, 230, 255}) const;
  // A soft dark band down from the top of the screen, under a menu's
  // title and subtitle, so they read over snow or sand (legible.h).
  void titleBand() const;
  // A soft dark band `tall` px in from the top or the bottom edge, `alpha` (0..1) dark at it.
  void band(bool bottom, float tall, float alpha) const;
  // A soft-edged dark patch round r, fading out over `feather` px.
  void patch(struct Rectangle r, float feather, float alpha) const;
  // As text, shrunk (never grown) to fit `width`.
  void textFit(const std::string& s, float x, float y, float size, float width, Color col, int align = 0) const;
  float measure(const std::string& s, float size) const;
  // A number that changes as it's read, on the scene: every digit as wide as
  // a 0, so it doesn't jitter. Then its unit, smaller. Returns the whole width.
  float number(const std::string& value, const std::string& unit, float x, float y, float size, float unitSize, int align = 0) const;
  // The dark see-through ground under a table or a list.
  void panel(struct Rectangle r, Color fill = {12, 20, 16, 200}) const;
  // A row, tile or button; the picked one is chalk (write on it in rowInk).
  void row(struct Rectangle r, bool on) const;
  static Color rowInk(bool on, bool quiet = false);
  // A menu screen's title, top left, and a line under it; and the bands behind it and the hints.
  void heading(const std::string& title, const std::string& sub = "") const;
  // What the buttons do, along the bottom: "A: start   B: back" (three
  // spaces between them), the buttons drawn as such.
  void hints(const std::string& s, float x) const;
  void button(const std::string& letter, float x, float y, float size) const;  // its ring, x its left
  // A road's heights (evenly spaced, metres) as hills coloured by their
  // steepness; line: the chalk line along their tops, px; here: 0..1 along,
  // the marker (none below 0), what's behind it darkened.
  void hills(const std::vector<float>& heights, float length, struct Rectangle r, float line, float here = -1) const;

 private:
  // Which atlas draws text this big: small text from a small one, so it
  // isn't squeezed from the big one and loses its thin strokes; and the
  // biggest numbers from their own.
  const Font& fontFor(float size) const { return size < kSmallFontBelow && fontSmall_.texture.id ? fontSmall_ : font_; }
  static constexpr float kSmallFontBelow = 38;
  void digits(const Font& f, const std::string& s, float x, float y, float size, Color col) const;
  float digitsWidth(const Font& f, const std::string& s, float size) const;
  void drawToast();
  Font font_{}, fontSmall_{}, fontDigits_{};
  std::string toastTitle_, toastSub_;
  float toastLeft_ = 0, toastTotal_ = 1;
};

// The ride screen: the kinds of ride listed down the left, and the picked
// one's page beside them: its hills, its settings, and Start. The place also
// has a screen of its own (a photograph of each),
// which the handlebars always pass through after a ride's card. From cycle-trainer's Menu::workoutScreen, driven by actions
// (input.h) rather than keys and the mouse, so a gamepad does all of it.
// B goes back to who's riding (riders.h). The day's suggestion (suggest.h)
// is said top right, and Y picks it.
#pragma once
#include "hud.h"
#include "input.h"
#include "profile.h"
#include "suggest.h"
#include "workout.h"

struct MenuResult {
  bool start = false;  // ride this
  bool back = false;   // B on the ride screen: who's riding?
  int card = 0;        // which card, for kRideCards
  WorkoutSpec spec;
};

class RideMenu {
 public:
  RideMenu(Profiles& profiles, Hud& hud) : profiles_(profiles), hud_(hud) {}
  // Draws the screen (2D, over whatever is behind) and takes this frame's
  // actions, and the bridge's menu touches meant for this menu.
  MenuResult frame(const Input& in, const std::vector<MenuEvent>& touches = {});
  // The same screen for the handlebars: the cards, then a card's settings
  // as a list, then one setting as a value to step. Between the cards and
  // the settings comes the scenery, as cards of its own. key changes with the menu.
  GameMenu handlebar();
  Profile& profile() { return profiles_.list[size_t(profiles_.last)]; }
  bool picking() const { return bar_ == Bar::Scenery; }  // a place or a route, on a screen of its own
  void open();  // on the card the rider picked last
  void openScenery(bool routes);  // on the places (rolling hills'), or the named routes

 private:
  Profiles& profiles_;
  Hud& hud_;
  int cursor_ = 0;  // 0 the cards, 1.. the settings, then Start
  int mode_ = 0;    // the card
  Suggestion suggest_;  // worked out as the screen opens
  bool leave_ = false;  // Back touched on the handlebars' cards
  void takeSuggestion();
  // Where the handlebars are: the cards, the card's settings, one setting,
  // or the scenery screen (which the TV shows too).
  enum class Bar { Cards, Settings, Value, Scenery } bar_ = Bar::Cards;
  int barRow_ = 0;  // the setting, for Value

  struct Opt {
    const char* label;
    float* f;  // one of f or i
    int* i;
    float lo, hi, step;
    const char* unit;
    const char* const* names = nullptr;  // words for 0, 1, ... instead of numbers
  };
  int sameRoute_ = 0, control_ = 0, routeAt_ = 0;  // as numbers to step (see options)
  std::vector<int> cards() const;
  WorkoutSpec& spec();                  // the card's, kept on the profile
  std::vector<Opt> options(WorkoutSpec& w);
  static std::vector<int> barRows(const std::vector<Opt>& opts);  // the handlebars' settings list: all but Scenery
  static int sceneryRow(const std::vector<Opt>& opts);
  MenuResult routeScreen(const Input& in);    // the named routes, in its place on their card
  bool oneButton() const;                     // a card with nothing to set
  std::string todayText() const;              // today's place and length
  std::string rideTitle() const;              // the card's name, or the route's
  MenuResult sceneryScreen(const Input& in);  // the scenery screen on the TV
  void settle(WorkoutSpec& w);          // after a change: back from the numbers, ranges kept ranges
  static std::string valueText(const Opt& o);
  static void step(Opt& o, float dv);
  bool touch(const MenuEvent& e);       // true: start the ride
};
